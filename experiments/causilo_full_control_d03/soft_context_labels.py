"""Distill a booking-held tree teacher into the labels of a fixed Causilo context."""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.catboost_single_missing_d03.run import CATEGORIES, fit as fit_tree
from experiments.causilo_full_control_d03.run import comparison
from experiments.lightpfn_d02.run import DESIGN, load_manifest, model_factory
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_four_member

TAG = "causilo_soft_context_labels_d03"
OUT = ART / TAG
REPORT = ROOT / "reports" / TAG


def teacher_scores(tag, x, y, ids, groups, train, support, *, cache_dir=OUT):
    path = cache_dir / f"{tag}_teacher.npz"
    if not path.exists():
        scores = np.full(len(support),np.nan)
        inner_folds = np.full(len(support),-1)
        splitter = GroupKFold(n_splits=3, shuffle=True, random_state=441)
        for k,(inside,held) in enumerate(splitter.split(train, groups=groups[train])):
            t = train[inside]
            slots = np.flatnonzero(np.isin(support,train[held]))
            q = support[slots]
            assert not np.intersect1d(groups[t],groups[q]).size
            scores[slots] = fit_tree(x,y,t).predict_proba(x.iloc[q])[:,1]
            inner_folds[slots] = k
        assert np.isfinite(scores).all() and (inner_folds>=0).all()
        np.savez_compressed(path, train=ids[train], support=ids[support], scores=scores, inner=inner_folds)
    with np.load(path) as z:
        np.testing.assert_array_equal(z["train"],ids[train])
        np.testing.assert_array_equal(z["support"],ids[support])
        return z["scores"]


def model_probability(tag, factory, x, y, ids, support, query, count_one):
    path = OUT / f"{tag}.npz"
    if not path.exists():
        rows = np.repeat(support,2)
        labels = np.tile([0,1],len(support))
        counts = np.c_[8-count_one,count_one].ravel()
        model = factory()
        model.fit(x.iloc[rows],labels,sample_count=counts)
        p = model.predict_proba(x.iloc[query])[:,1].astype(float)
        assert np.isfinite(p).all() and np.all((p>=0) & (p<=1))
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, query=ids[query], support=ids[support], hard_y=y[support], count_one=count_one, p=p)
        temp.replace(path)
    with np.load(path) as z:
        for key,expected in (("query",ids[query]),("support",ids[support]),("hard_y",y[support]),("count_one",count_one)):
            np.testing.assert_array_equal(z[key],expected)
        return z["p"]


def main():
    x,y,groups,ids = load_manifest()
    roster,truth,parent,known,later = load_four_member()
    np.testing.assert_array_equal(ids,roster)
    np.testing.assert_array_equal(y,truth)
    n = len(y)
    tree = x.copy()
    for c in CATEGORIES:
        tree[c]=tree[c].fillna("__MISSING__").astype(str)
    with np.load(DESIGN/"design.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        folds,reserved=z["folds"][0,:n],z["reserved"][:n]
    factory = model_factory("causilo_full")
    true_native, shuffled_native, prediction = (np.full(n,np.nan) for _ in range(3))
    results = dict(reference=59260190,folds={},method="Across three inner booking folds, train a CatBoost teacher using only eligible outer-training bookings. For each of the 2048 fixed labelled support passengers, assign six copies to the observed class and two copies to the rounded teacher probability. Keep feature rows compressed using native Causilo sample_count. Shuffle the teacher contribution only within each original outcome as control, preserving both class frequencies. Half the true-minus-shuffled log odds adjusts the scored model.",
                   pilot="Stop if the controlled native probabilities and the transferred forecast both fail to gain on the first two held-booking folds. Run full if both gain overall.")
    for k in (4,0,1,2,3,"full"):
        tag = "full" if k=="full" else f"fold{k}"
        train = np.arange(n) if k=="full" else np.flatnonzero(~reserved & (folds!=k))
        query = np.arange(n,len(ids)) if k=="full" else np.flatnonzero(known & (folds==k))
        with np.load(ART/"tabicl_cluster_context_d02"/f"{tag}_ordinary.npz") as fixed:
            support = fixed["support"]
            np.testing.assert_array_equal(ids[support],fixed["support_ids"])
            np.testing.assert_array_equal(y[support],fixed["support_labels"])
            np.testing.assert_array_equal(query,fixed["ask"])
        assert len(np.unique(support))==2048 and np.isin(support,train).all()
        assert not np.intersect1d(groups[train],groups[query]).size
        teacher = teacher_scores(tag,tree,y,ids,groups,train,support)
        contribution = np.rint(2*teacher).astype(int)
        counts = 6*y[support]+contribution
        placebos = counts.copy()
        rng = np.random.default_rng(441)
        for label in (0,1):
            rows = y[support]==label
            placebos[rows] = rng.permutation(counts[rows])
            assert counts[rows].sum()==placebos[rows].sum()
        actual = model_probability(tag+"_true",factory,x,y,ids,support,query,counts)
        random = model_probability(tag+"_permuted",factory,x,y,ids,support,query,placebos)
        proposed = replay(parent[query],random,actual,.5,1e-7)
        if k=="full":
            results["test_changes"] = int(((proposed>=.5)!=(parent[query]>=.5)).sum())
            results["status"] = "full_fit"
        else:
            true_native[query],shuffled_native[query],prediction[query] = actual,random,proposed
            obs = np.isfinite(prediction)
            results["folds"][k] = dict(teacher_positive_mass=int(counts.sum()),soft_labels=int(((counts>0)&(counts<8)).sum()),
                shuffled_labels=int((counts!=placebos).sum()),native=comparison(y[query],random,actual),
                transfer=comparison(y[query],parent[query],proposed))
            results["native"] = comparison(y[obs],shuffled_native[obs],true_native[obs])
            results["overall"] = comparison(y[obs],parent[:n][obs],prediction[obs])
            results["later"] = comparison(y[later],parent[:n][later],prediction[later])
            if k==3:
                np.testing.assert_array_equal(obs,known)
            if (k==0 and max(results[s]["net"] for s in ("native","overall"))<=0) or (
                    k==3 and min(results[s]["net"] for s in ("native","overall"))<=0):
                results["status"]="retired"
        (REPORT/"results.json").write_text(json.dumps(results,indent=2)+"\n")
        print(tag,results["native"],results["overall"],flush=True)
        if results.get("status")=="retired":
            break


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    with threadpool_limits(2):
        main()
