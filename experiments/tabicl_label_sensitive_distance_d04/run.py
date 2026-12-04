"""Add variation in the row representation caused by true anchor labels to context retrieval."""
from pathlib import Path
import json
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.regional_overlap_d04.run import shuffled_by_booking
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_hierarchical_regions_d04 import worker as hierarchy
from experiments.tabicl_nested_reliability_d04.run import native
from experiments.tabicl_row_representation_d03 import run as encoder
from scored_context_incumbent import ART,load_crossed_region,representation_contexts

OUT=ART/"tabicl_label_sensitive_distance_d04"
REPORT=ROOT/"reports"/OUT.name


def normalized_pcs(values,n):
    fit=PCA(n_components=32,svd_solver="randomized",random_state=441).fit(values[:n])
    scores=fit.transform(values).astype(float)
    scale=np.sqrt(np.mean(np.sum(scores[:n]**2,axis=1)))
    if scale<1e-7:
        raise ValueError("The label intervention gives no resolvable representation variance.")
    return scores/scale,scale


def make_plan(tag,x,y,ids,train,q,anchor,source):
    path=OUT/f"{tag}_geometry.npz"
    order=np.argsort(ids[anchor],kind="stable")
    sorted_ids=ids[anchor][order]
    groups=np.array([s[:4] for s in sorted_ids])
    labels=[y[anchor].copy()]
    for seed in (441,7741):
        shuffled,_=shuffled_by_booking(labels[0][order],groups,sorted_ids,seed)
        target=labels[0].copy()
        target[order]=shuffled
        np.testing.assert_array_equal(np.sort(target),np.sort(labels[0]))
        labels.append(target)
    if not path.exists():
        hierarchy.geometry(tag)
        with np.load(hierarchy.OUT/f"{tag}_geometry.npz") as orig:
            assert orig["source_hash"].item()==source
            np.testing.assert_array_equal(orig["train"],train)
            np.testing.assert_array_equal(orig["q"],q)
            base=orig["coords"]
        base=base/np.sqrt(np.mean(np.sum(base[:len(train)]**2,axis=1)))
        hidden=[]
        for label in labels:
            model=encoder.estimator(1,"repr")
            model.fit(x.iloc[anchor],label)
            assert model.model_.col_embedder.target_aware and len(model.model_kv_cache_)==1
            rows=np.r_[train,q]
            rep=encoder.representations(model,x,rows)
            probe=np.linspace(len(rows)-1,0,19,dtype=int)
            same=encoder.representations(model,x,rows[probe])
            np.testing.assert_allclose(same,rep[probe],rtol=2e-4,atol=4e-4)
            hidden.append(rep)
        plans,assignments,scales=[],[],[]
        for value in (hidden[0]-hidden[1],hidden[2]-hidden[1]):
            pc,scale=normalized_pcs(value,len(train))
            combined=np.column_stack([base,pc])
            cluster=KMeans(n_clusters=6,n_init=10,random_state=441,algorithm="lloyd").fit(combined[:len(train)])
            distance=cluster.transform(combined[:len(train)])
            plans.append(np.stack([np.sort(train[np.argsort(v,kind="stable")[:2048]]) for v in distance.T]))
            assignments.append(cluster.predict(combined[len(train):]))
            scales.append(scale)
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,train=train,q=q,anchor=anchor,labels=labels,source=source,
                            supports=plans,assignments=assignments,delta_scales=scales)
        tmp.replace(path)
    with np.load(path) as z:
        for key,v in (("train",train),("q",q),("anchor",anchor),("labels",labels),("source",source)):
            np.testing.assert_array_equal(z[key],v)
        return z["supports"],z["assignments"],z["delta_scales"]


def main():
    torch.set_num_threads(1)
    ids,y,champ,known,late=load_crossed_region()
    n=len(y)
    contexts=list(representation_contexts(ids,n,known))
    oof=np.full((4,n),np.nan)
    report=dict(reference=59326492,folds={},
                method="Use identical anchor rows, raw inputs and frozen TabICL weights to encode each passenger three times under true outcomes and two whole-booking permutations of those outcomes. Augment the original learned coordinates with 32 PCA coordinates from true-minus-permuted representations, giving both spaces equal mean squared radius. The matched control uses two different permuted representations in the difference. Each arm learns six regions from its eligible training pool and fits a four-view classifier on the 2048 nearest real labeled examples. Transfer one quarter of the true arm versus original regional log odds to the scored parent.",
                gate="Stop at the two-fold pilot if neither native nor transferred pooled accuracy increases. At five folds require positive transferred gains over the scored and the displaced control, with nonnegative late accuracy or three folds improved.")
    for k in (4,0,1,2,3,"full"):
        tag="full" if k=="full" else f"fold{k}"
        q,_,old=contexts[-1 if k=="full" else k]
        x,truth,roster,t,held,anchor,_,_,source=hierarchy.inputs(tag)
        for a,b in ((ids,roster),(y,truth),(q,held)):
            np.testing.assert_array_equal(a,b)
        supports,routes,scales=make_plan(tag,x,y,ids,t,q,anchor,source)
        predictions=[]
        for i,name in enumerate(("true","permuted")):
            if k=="full" and i==1:
                break
            p=np.full(len(q),np.nan)
            for c,s in enumerate(supports[i]):
                assert len(np.unique(s))==2048 and np.isin(s,t).all()
                mask=routes[i]==c
                p[mask]=native(OUT/f"{tag}_{name}{c}.npz",x,y,ids,s,q[mask])
            assert np.isfinite(p).all()
            predictions.append(p)
        new=predictions[0]
        score=replay(champ[q],old,new,.25,1e-7)
        if k=="full":
            report["changed_vs_59326492"]=int(((score>=.5)!=(champ[q]>=.5)).sum())
            freeze(ids[q],champ[q],old,new,score,report,version="rank_first_label_sensitive_retrieval",weight=.25)
            return
        placebo=replay(champ[q],old,predictions[1],.25,1e-7)
        oof[:,q]=[old,new,score,placebo]
        obs=np.isfinite(oof[2])
        report["folds"][k]=dict(delta=comparison(y[q],champ[q],score),real_null_pca_radii=scales.tolist())
        report["all"]=comparison(y[obs],champ[:n][obs],oof[2,obs])
        report["native"]=comparison(y[obs],oof[0,obs],oof[1,obs])
        report["control"]=comparison(y[obs],oof[3,obs],oof[2,obs])
        report["late"]=comparison(y[late],champ[:n][late],oof[2,late])
        stop=k==0 and max(report[j]["net"] for j in ("all","native"))<=0
        if k==3:
            np.testing.assert_array_equal(obs,known)
            positive=sum(f["delta"]["net"]>0 for f in report["folds"].values())
            stop=min(report[j]["net"] for j in ("all","control"))<=0 or (report["late"]["net"]<0 and positive<3)
        report["status"]="retired" if stop else ("eligible" if k==3 else "running")
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(tag,report["all"]["net"],report["native"]["net"],report["control"]["net"],report["status"],flush=True)
        if stop:
            return


if __name__=="__main__":
    for d in (OUT,REPORT):
        d.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
