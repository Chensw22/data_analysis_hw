"""Retrieve demonstrations using train-only PCA of label-free Causilo row representations."""
from contextlib import ExitStack
from pathlib import Path
import json
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"experiments/lightpfn_d02"))
from run import DESIGN,load_manifest
from experiments.causilo_cluster_context_d02.run import RELEASE, CausiloClassifier, LIMIT, K, SEED
from scored_context_incumbent import load_cluster
from causilo.v1_5.nn.embeddings import FeatureEmbedding
from causilo.v1_5.nn.prediction import PredictionBlock


def classifier():
    return CausiloClassifier(checkpoint_path=RELEASE/"model.safetensors",device="mps",mode="light",
                             max_context=LIMIT,use_kv_cache=True,random_state=SEED)


def embed(model,x,bank,ask,labels):
    captured=[]
    def capture(block,rows,cache,weights=None):
        captured.append(rows.detach().reshape(-1,rows.shape[-1]).cpu().float().numpy())
        return rows
    with ExitStack() as stack:
        # The feature stage also injects context targets before learning column summaries.
        # Bypass both additions, then take the row stage's output before prediction attention.
        stack.enter_context(patch.object(FeatureEmbedding,"add_context_targets",lambda self,rows,target:rows))
        stack.enter_context(patch.object(PredictionBlock,"add_context_targets",lambda self,rows,target:rows))
        stack.enter_context(patch.object(PredictionBlock,"query",capture))
        model.fit(x.iloc[bank],labels)
        for part in np.array_split(ask, (len(ask)+255)//256):
            model.predict_proba(x.iloc[part])
    array=np.concatenate(captured)
    assert array.shape==(len(ask),1024) and np.isfinite(array).all()
    return array


def distances(x,group,train,query,fold):
    seed=np.random.default_rng(11302)
    group_names=seed.permutation(np.unique(group[train]))
    subset=[]
    length=0
    for order in group_names:
        rows=train[group[train]==order]
        if length+len(rows)<=512:
            subset.extend(rows)
            length+=len(rows)
        if length==512:
            break
    bank=np.sort(subset)
    assert len(bank)==512 and not np.isin(group[bank],group[query]).any()
    # The geometry extractor receives arbitrary dummy target IDs only to satisfy the classifier input contract.
    synthetic=np.arange(len(bank))%2
    alternate=seed.permutation(synthetic)
    assert (alternate!=synthetic).sum()>180
    geometry=classifier()
    sample=np.r_[train[:23],query[:24]]
    a=embed(geometry,x,bank,sample,synthetic)
    b=embed(geometry,x,bank,sample,alternate)
    difference=float(np.abs(a-b).max())
    np.testing.assert_array_equal(a,b)
    exact=embed(geometry,x,bank,np.r_[train,query],synthetic)
    dimension=PCA(n_components=16,svd_solver="randomized",random_state=441)
    local=dimension.fit_transform(exact[:len(train)])
    ask=dimension.transform(exact[len(train):])
    algorithm=KMeans(n_clusters=K,n_init=10,random_state=SEED,algorithm="lloyd").fit(local)
    return algorithm.transform(local),algorithm.predict(ask),dict(fold=fold,pca_explained=float(dimension.explained_variance_ratio_.sum()),
        label_bit_flips=int((alternate!=synthetic).sum()),label_invariance_rows=len(sample),
        max_difference_after_changed_labels=difference,encoder_reference_rows=len(bank))


def odds(p):
    return logit(p.astype(float).clip(1e-7,1-1e-7))


def measure(y,base,new):
    before=(base>=.5)==y
    after=(new>=.5)==y
    return dict(rows=len(y),old_correct=int(before.sum()),new_correct=int(after.sum()),
                fixed=int((~before&after).sum()),harmed=int((before&~after).sum()),
                net=int(after.sum()-before.sum()),log_loss=float(-np.log(np.where(y,new,1-new).clip(1e-9)).mean()))


def run():
    torch.set_num_threads(2)
    x,y,g,ids=load_manifest()
    anchor_ids,truth,champ,known,late=load_cluster()
    np.testing.assert_array_equal(ids,anchor_ids)
    np.testing.assert_array_equal(y,truth)
    n=len(y)
    with np.load(DESIGN/"design.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        fold,reserve=z["folds"][0,:n],z["reserved"][:n]
    with np.load(ROOT/"artifacts/causilo_cluster_context_d02/aligned.npz") as z:
        np.testing.assert_array_equal(ids[:n],z["ids"])
        raw=z["conditioned"]
    folder=ROOT/"artifacts/causilo_unsupervised_neighbors_d02"
    out=ROOT/"reports/causilo_unsupervised_neighbors_d02"
    folder.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    report={"reference":59258194,"folds":{},"method":"Replace the raw-field six-center retrieval logits by a half-step towards row-embedding retrieval. "
            "The geometry encoder has both target injection steps removed; only dummy class IDs enter it. PCA and six centers are fitted on the fold's "
            "training rows. Predictions use Causilo Light, actual labels, original 15 columns and 2048 nearest training rows."}
    score=np.full(len(ids),np.nan)
    def predict(k,t,q):
        assert not np.isin(g[t],g[q]).any()
        path=folder/f"fold{k}.npz"
        if path.exists():
            with np.load(path) as z:
                np.testing.assert_array_equal(ids[t],z["train"])
                np.testing.assert_array_equal(ids[q],z["ids"])
                return z["p"],json.loads(z["trace"].item())
        distance,cluster,trace=distances(x,g,t,q,k)
        model=classifier()
        p=np.empty(len(q))
        trace["clusters"]=[]
        for gate in range(K):
            bank=np.sort(t[np.argsort(distance[:,gate],kind="stable")[:LIMIT]])
            positions=np.flatnonzero(cluster==gate)
            trace["clusters"].append(len(positions))
            if len(positions):
                model.fit(x.iloc[bank],y[bank].astype(int))
                p[positions]=np.concatenate([model.predict_proba(x.iloc[q[a]])[:,1] for a in np.array_split(positions,(len(positions)+255)//256)])
        assert np.isfinite(p).all() and np.ptp(p)>.1
        np.savez_compressed(path,train=ids[t],ids=ids[q],p=p,trace=json.dumps(trace))
        return p,trace
    for k in [4,0,1,2,3]:
        q=np.flatnonzero(known & (fold==k))
        t=np.flatnonzero(~reserve & (fold!=k))
        score[q],trace=predict(k,t,q)
        updated=expit(odds(champ[q])+.5*(odds(score[q])-odds(raw[q])))
        info={"trace":trace,"retrieval":measure(y[q],raw[q],score[q]),"champion":measure(y[q],champ[q],updated)}
        report["folds"][str(k)]=info
        print(k,info,flush=True)
        (out/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        if k==0:
            nets=[v["champion"]["net"] for v in report["folds"].values()]
            if sum(nets)<=0:
                report["outcome"]="The prechosen pilot did not improve the champion across the two booking splits."
                (out/"results.json").write_text(json.dumps(report,indent=2)+"\n")
                return
    q=np.flatnonzero(known)
    adjusted=expit(odds(champ[q])+.5*(odds(score[q])-odds(raw[q])))
    report["all"]=measure(y[q],champ[q],adjusted)
    if report["all"]["net"]>0:
        q=np.arange(n,len(ids))
        score[q],trace=predict("full",np.arange(n),q)
        source=ROOT/"artifacts/proposal_rank_first_cluster_context/prediction_packet.npz"
        with np.load(source) as z:
            np.testing.assert_array_equal(ids[q],z["ids"])
            old_retrieval=z["conditional"]
        updated=expit(odds(champ[q])+.5*(odds(score[q])-odds(old_retrieval)))
        report["real_test"]=dict(rows=len(q),changed=int(((updated>=.5)!=(champ[q]>=.5)).sum()),trace=trace)
        np.savez_compressed(folder/"full_prediction.npz",ids=ids[q],p=updated)
    (out/"results.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    with threadpool_limits(2):
        run()
