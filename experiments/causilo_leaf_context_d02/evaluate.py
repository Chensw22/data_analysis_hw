"""Use out-of-booking CatBoost leaf representations to retrieve Causilo context passengers."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from scipy.sparse import csr_matrix
from scipy.special import expit, logit
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_cluster_context_d02 import run as control

OUT = ROOT/"artifacts/causilo_leaf_context_d02"
REPORT = ROOT/"reports/causilo_leaf_context_d02"
TREES = 160
DEPTH = 4


def encode_leaves(leaves):
    # Reserved dimensions for each tree's possible terminal nodes give unseen leaves
    # the same length as leaves observed in the context set.
    assert leaves.shape[1] == TREES and leaves.max() < 2**DEPTH
    rows = len(leaves)
    columns = leaves.astype(np.int32) + np.arange(TREES, dtype=np.int32)*2**DEPTH
    pointers = np.arange(rows+1, dtype=np.int32)*TREES
    return csr_matrix((np.ones(leaves.size, dtype=np.float32),columns.ravel(),pointers),
                      shape=(rows,TREES*2**DEPTH))


def train_selector(train_features, train_y, query_features):
    tree = CatBoostClassifier(iterations=TREES, depth=DEPTH, learning_rate=.05, random_seed=control.SEED,
                              loss_function="Logloss", verbose=False, allow_writing_files=False, thread_count=3)
    tree.fit(train_features, train_y, cat_features=control.CATEGORICAL)
    learning = encode_leaves(tree.calc_leaf_indexes(train_features))
    querying = encode_leaves(tree.calc_leaf_indexes(query_features))
    centers = KMeans(n_clusters=control.K, n_init=10, random_state=control.SEED, algorithm="lloyd")
    centers.fit(learning)
    return centers.transform(learning), centers.predict(querying)


def log_delta(parent, trial, baseline):
    bounded = lambda p: np.clip(p,1e-7,1-1e-7)
    return expit(logit(bounded(parent)) + .5*(logit(bounded(trial)) - logit(bounded(baseline))))


def evaluate(all_folds):
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    ids,y,incumbent,known,later = control.load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/"data/official"/f"{part}.csv",
                       usecols=lambda key: key not in ("Name","Transported")) for part in ("train","test")],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    expanded, original, groups = control.features(frame)
    x = expanded[original]
    assert len(original) == 15
    tree_x = x.copy()
    for col in control.CATEGORICAL:
        tree_x[col] = tree_x[col].fillna("__MISSING__").astype(str)
    with np.load(control.BANK/"design.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        np.testing.assert_array_equal(y,z["y"])
        fold, reserved = z["folds"][0], z["reserved"]
    with np.load(control.OUT/"aligned.npz") as z:
        np.testing.assert_array_equal(ids[:n],z["ids"])
        np.testing.assert_array_equal(y,z["y"])
        np.testing.assert_array_equal(known,z["known"])
        np.testing.assert_array_equal(incumbent[:n],z["leader"])
        raw,unsup,unsup_half = z["original"],z["conditioned"],z["half_delta"]
    predicted = np.full(n,np.nan)
    stage = "all_folds" if all_folds else "screen"
    meta = dict(trees=TREES,depth=DEPTH,learning_rate=.05,seed=control.SEED,k=control.K,
                support_rows=control.LIMIT,fields=original,device=device,half_delta_weight=.5)
    fp = hashlib.sha256(Path(__file__).read_bytes()+json.dumps(meta,sort_keys=True).encode()).hexdigest()
    output = dict(reference="59254610",settings=meta,fingerprint=fp,stage=stage,folds={})
    for k in (control.FOLDS if all_folds else (4,0)):
        with np.load(control.BANK/f"reserved-raw-80971_{k}_references.npz") as z:
            np.testing.assert_array_equal(ids,z["ids"])
            t = z["train"]
            q = np.intersect1d(z["query"],np.flatnonzero(known))
            np.testing.assert_array_equal(t,np.flatnonzero((fold[:n]!=k)&~reserved[:n]))
            np.testing.assert_array_equal(q,np.flatnonzero((fold[:n]==k)&known))
            np.testing.assert_array_equal(z["y_train"],y[t])
            assert not np.intersect1d(groups[t], groups[q]).size
        foldfile = OUT/f"fold{k}.npz"
        if foldfile.exists():
            with np.load(foldfile) as record:
                assert str(record["fingerprint"]) == fp
                np.testing.assert_array_equal(t,record["train"])
                np.testing.assert_array_equal(q,record["query"])
                predicted[q] = record["p"]
        else:
            distance, cluster = train_selector(tree_x.iloc[t], y[t].astype(int), tree_x.iloc[q])
            selected_rows = []
            for c in range(control.K):
                support = np.sort(t[np.argsort(distance[:,c],kind="stable")[:control.LIMIT]])
                ask = q[cluster==c]
                selected_rows.append(support)
                assert len(support)==control.LIMIT and not np.intersect1d(groups[support],groups[ask]).size
                if not len(ask):
                    continue
                model = control.CausiloClassifier(checkpoint_path=control.RELEASE/"model.safetensors",device=device,
                                random_state=control.SEED, mode="light", max_context=control.LIMIT, use_kv_cache=True)
                model.fit(x.iloc[support],y[support].astype(int))
                for block in np.array_split(ask,(len(ask)+95)//96):
                    predicted[block] = model.predict_proba(x.iloc[block])[:,1]
                print(f"fold {k}, cluster {c}: {len(ask)} queries",flush=True)
            assert np.isfinite(predicted[q]).all()
            tmp = foldfile.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,train=t,query=q,ids=ids[q],p=predicted[q],cluster=cluster,
                                all_supports=np.stack(selected_rows),fingerprint=fp)
            tmp.replace(foldfile)
    tested = np.isfinite(predicted)
    chief = incumbent[:n]
    half = log_delta(chief,predicted,raw)
    add_leaf = log_delta(chief,predicted,unsup)
    contrasts = dict(leaf_vs_raw=(raw,predicted),leaf_vs_unsupervised=(unsup,predicted),
                     unsupervised_vs_raw=(raw,unsup),leaf_half_vs_champion=(chief,half),
                     existing_unsupervised_half_vs_champion=(chief,unsup_half),
                     leaf_half_vs_unsupervised_half=(unsup_half,half),
                     leaf_minus_unsupervised_half_vs_champion=(chief,add_leaf))
    def stats(mask):
        return {name:control.metrics(y,before,after,mask) for name,(before,after) in contrasts.items()}
    for k in (control.FOLDS if all_folds else (4,0)):
        output["folds"][str(k)]=stats(tested&(fold[:n]==k))
    output["cohorts"]={name:stats(tested&mask) for name,mask in (("known",known),("earlier",known&~later),("later",later))}
    np.savez_compressed(OUT/f"{stage}_aligned.npz",ids=ids[:n],known=known,evaluated=tested,supervised=predicted,
                        unsupervised=unsup,raw=raw,incumbent=chief,half=half,leaf_minus_unsupervised_half=add_leaf)
    (REPORT/f"{stage}.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output["cohorts"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-folds",action="store_true")
    with threadpool_limits(3):
        evaluate(parser.parse_args().all_folds)
