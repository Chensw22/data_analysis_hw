"""Isolate the anchors used to learn the representation geometry of a scored regional TabICL."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys

for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[var]="1"
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.tabicl_row_representation_d03 import run as original
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART,load_crossed_region,load_eight_region

OUT=ART/"tabicl_anchor_stability_d04"
REPORT=ROOT/"reports"/OUT.name
HASH="bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"


def sampler(pool, y, seed):
    # Original context sampler uses the member index as a SeedSequence spawn key.
    r=np.random.default_rng(np.random.SeedSequence(seed,spawn_key=(0,)))
    rows=np.sort(r.choice(len(pool),size=2048,replace=False))
    chosen=pool[rows]
    assert np.array_equal(np.unique(y[chosen]),np.unique(y[pool]))
    return chosen


def inputs(tag):
    x,y,groups,ids=original.four.load_manifest()
    for c in x.select_dtypes(include=["string","object"]).columns:
        x[c]=x[c].astype(object).where(x[c].notna(),np.nan)
    with np.load(original.OUT/f"{tag}_geometry.npz") as g:
        train,q,anchor=g["train"],g["query"],g["anchor"]
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as g:
        expected=np.arange(len(y)) if tag=="full" else np.flatnonzero(
            ~g["reserved"][:len(y)] & (g["folds"][0,:len(y)]!=int(tag[-1])))
        np.testing.assert_array_equal(train,expected)
    np.testing.assert_array_equal(sampler(train,y,441),anchor)
    pool=train[~np.isin(groups[train],groups[anchor])]
    second=sampler(pool,y,17771)
    assert not np.intersect1d(groups[anchor],groups[second]).size
    assert not np.intersect1d(groups[train],groups[q]).size
    return x,y,groups,ids,train,q,anchor,pool,second


def geometry(tag):
    x,y,groups,ids,t,q,anchor,pool,second=inputs(tag)
    path=OUT/f"{tag}_geometry.npz"
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["second_anchor"],second)
            np.testing.assert_array_equal(z["train"],t)
            np.testing.assert_array_equal(z["query"],q)
        return
    assert sha256(original.four.WEIGHT)==HASH
    encoder=original.estimator(1,"repr")
    encoder.fit(x.iloc[second],y[second])
    assert len(encoder.model_kv_cache_)==1
    rows=np.r_[t,q]
    h=original.representations(encoder,x,rows)
    check=np.linspace(len(rows)-1,0,31,dtype=int)
    probe=original.representations(encoder,x,rows[check])
    np.testing.assert_allclose(probe,h[check],atol=3e-4,rtol=1e-4)
    pc=PCA(n_components=32,svd_solver="randomized",random_state=441).fit(h[:len(t)])
    z=pc.transform(h).astype(np.float64)
    kmeans=KMeans(n_clusters=6,n_init=10,algorithm="lloyd",random_state=441).fit(z[:len(t)])
    dist=kmeans.transform(z[:len(t)])
    supports=np.stack([np.sort(t[np.argsort(dist[:,c],kind="stable")[:2048]]) for c in range(6)])
    assign=kmeans.predict(z[len(t):])
    temp=path.with_suffix(".tmp.npz")
    np.savez_compressed(temp,train=t,query=q,anchor=anchor,second_anchor=second,pool=pool,
                        anchor_ids=ids[second],anchor_labels=y[second],assign=assign,support=supports,
                        shared_bookings=len(np.intersect1d(groups[anchor],groups[second])),
                        dimension=h.shape[1],retained_variance=pc.explained_variance_ratio_.sum(),
                        native_repeat_error=np.max(np.abs(probe-h[check])),
                        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    temp.replace(path)
    print(tag,"geometry",len(pool),float(pc.explained_variance_ratio_.sum()),flush=True)


def expert(tag,c):
    x,y,groups,ids,t,q,anchor,pool,second=inputs(tag)
    with np.load(OUT/f"{tag}_geometry.npz") as z:
        s=z["support"][c]
        selected=q[z["assign"]==c]
        np.testing.assert_array_equal(z["second_anchor"],second)
    assert len(np.unique(s))==len(s)==2048 and np.isin(s,t).all()
    assert not np.intersect1d(groups[s],groups[q]).size
    path=OUT/f"{tag}_cluster{c}.npz"
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["query_ids"],ids[selected])
            np.testing.assert_array_equal(z["support_ids"],ids[s])
        return
    pred=np.empty(0)
    if len(selected):
        model=original.estimator(4,False)
        model.fit(x.iloc[s],y[s])
        pred=np.concatenate([model.predict_proba(x.iloc[selected[i:i+128]])[:,1]
                             for i in range(0,len(selected),128)]).astype(float)
    assert np.isfinite(pred).all() and np.all((pred>=0)&(pred<=1))
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,support=s,query=selected,support_ids=ids[s],query_ids=ids[selected],p=pred,
                        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    tmp.replace(path)
    print(tag,c,len(selected),flush=True)


def aggregate(tag,base,best):
    with np.load(original.OUT/f"{tag}_geometry.npz") as old,np.load(OUT/f"{tag}_geometry.npz") as new:
        q=old["query"]
        np.testing.assert_array_equal(q,new["query"])
        np.testing.assert_array_equal(old["anchor"],new["anchor"])
        assert new["shared_bookings"]==0 and np.intersect1d(new["anchor"],new["second_anchor"]).size==0
        pairs=np.array([[np.intersect1d(a,b,assume_unique=True).size for b in new["support"]] for a in old["support"]])
        assign1,assign2=old["assign"],new["assign"]
        support_overlap=pairs[assign1,assign2]
        joint=np.zeros((6,6),dtype=int)
        np.add.at(joint,(assign1,assign2),1)
        i,j=linear_sum_assignment(-joint)
        detail=dict(anchor_overlap=0,anchor_booking_overlap=0,pool_rows=len(new["pool"]),
                    anchor2_bookings=len(np.unique(np.char.partition(new["anchor_ids"],"_")[:,0])),
                    repeat_max=float(new["native_repeat_error"]),pca32_variance=float(new["retained_variance"]),
                    region_support_overlap_mean=float(support_overlap.mean()),
                    different_routings_after_best_label_alignment=int(len(q)-joint[i,j].sum()),
                    peak_geometry_mib=float(new["peak_mib"]))
    first,second=np.full(len(q),np.nan),np.full(len(q),np.nan)
    peaks=[]
    for directory,assn,out in ((original.OUT,assign1,first),(OUT,assign2,second)):
        for c in range(6):
            with np.load(directory/f"{tag}_cluster{c}.npz") as z:
                selection=assn==c
                np.testing.assert_array_equal(z["query"],q[selection])
                out[selection]=z["p"]
                if "peak_mib" in z: peaks.append(float(z["peak_mib"]))
    with np.load(original.four.OUT/f"{tag}_ordinary.npz") as z:
        np.testing.assert_array_equal(z["query"],q)
        ordinary=z["p"]
    average=(first+second)*.5
    a,b,m=(replay(base[q],ordinary,v,.5,1e-7) for v in (first,second,average))
    np.testing.assert_array_equal(a,best[q])
    scores=np.column_stack((a,b,m,first,second,average))
    np.savez_compressed(OUT/f"{tag}_aggregate.npz",q=q,base=base[q],ordinary=ordinary,
                        p=scores,intersection=support_overlap)
    detail["expert_peak_mib"]=max(peaks)
    return q,scores,detail


def measures(y,p):
    return {name:comparison(y,p[:,a],p[:,b]) for name,a,b in (
        ("mean_vs_59326492",0,2),("mean_vs_second_anchor",1,2),
        ("second_vs_59326492",0,1),("native_mean_vs_first",3,5),("native_second_vs_first",3,4))}


def run():
    ids,y,base,known,later=load_eight_region()
    second_ids,truth,best,known2,late2=load_crossed_region()
    for a,b in ((ids,second_ids),(y,truth),(known,known2),(later,late2)):
        np.testing.assert_array_equal(a,b)
    evidence=dict(reference=59326492,anchor_seed=17771,encoder_and_expert_seed=441,
                  method="Exclude all training bookings represented in anchor1, then apply the identical 2048-row member-index-zero sampling algorithm with seed 17771. Change only the anchor of the one-view representation model. Keep the ordinary four-view forecast fixed and evaluate four-view regional forecasts on two independently derived six-region partitions. Arithmetic mean is taken on the native regional probabilities.",
                  gate="Expand the two-fold trial if pooled mean beats the scored parent and at least ties the second anchor; apply the same rule on the five folds before export.",folds={})
    panels=[]
    for tag in ("fold4","fold0","fold1","fold2","fold3","full"):
        jobs=[("geometry",None)]+[("expert",k) for k in range(6)]
        for job,c in jobs:
            p=OUT/(f"{tag}_geometry.npz" if job=="geometry" else f"{tag}_cluster{c}.npz")
            if not p.exists():
                cmd=[sys.executable,"-Bu",str(Path(__file__).resolve()),job,tag]
                if c is not None: cmd.append(str(c))
                subprocess.run(cmd,check=True)
        q,scores,detail=aggregate(tag,base,best)
        if tag=="full":
            detail["test_changes_vs_59326492"]=int(np.sum((scores[:,2]>=.5)!=(scores[:,0]>=.5)))
            evidence["full"]=detail
            evidence["status"]="full_fit"
        else:
            evidence["folds"][tag]=dict(**detail,metrics=measures(y[q],scores))
            panels.append((q,scores))
            rows=np.concatenate([part[0] for part in panels])
            assert len(np.unique(rows))==len(rows) and known[rows].all()
            combined=np.concatenate([part[1] for part in panels])
            evidence["pooled"]=measures(y[rows],combined)
            if tag=="fold3":
                np.testing.assert_array_equal(np.sort(rows),np.flatnonzero(known))
            if tag in ("fold0","fold3"):
                m=evidence["pooled"]
                if m["mean_vs_59326492"]["net"]<=0 or m["mean_vs_second_anchor"]["net"]<0:
                    evidence["status"]="retired"
        (REPORT/"results.json").write_text(json.dumps(evidence,indent=2)+"\n")
        print(tag,evidence["pooled"]["mean_vs_59326492"]["net"],evidence.get("status","running"),flush=True)
        if evidence.get("status")=="retired":
            break


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("job",choices=["run","geometry","expert"])
    p.add_argument("tag",nargs="?")
    p.add_argument("cluster",nargs="?",type=int)
    args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    original.four.torch.set_num_threads(1)
    original.four.torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        if args.job=="run": run()
        elif args.job=="geometry": geometry(args.tag)
        else: expert(args.tag,args.cluster)
