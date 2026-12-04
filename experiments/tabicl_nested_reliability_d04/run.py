"""Calibrate regional retrieval using bookings withheld from all seven inner experts."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_hierarchical_regions_d04 import worker as geometry
from experiments.tabicl_row_representation_d03.run import estimator
from scored_context_incumbent import ART, load_crossed_region, representation_contexts

OUT=ART/"tabicl_nested_reliability_d04"
REPORT=ROOT/"reports"/OUT.name
EPS=1e-7


def native(path,x,y,ids,s,q,*,members=4):
    if not path.exists():
        p=np.empty(len(q))
        if len(q):
            model=estimator(members,False)
            model.fit(x.iloc[s],y[s])
            np.testing.assert_array_equal(model.classes_,[0,1])
            for i in range(0,len(q),256):
                chunk=q[i:i+256]
                p[i:i+len(chunk)]=model.predict_proba(x.iloc[chunk])[:,1]
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,training=ids[s],labels=y[s],ids=ids[q],p=p,members=members)
        tmp.replace(path)
    with np.load(path) as z:
        assert (int(z["members"]) if "members" in z else 4)==members
        for key,value in (("training",ids[s]),("labels",y[s]),("ids",ids[q])):
            np.testing.assert_array_equal(z[key],value)
        p=z["p"]
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    return p


def logs(p):
    return logit(np.clip(p,EPS,1-EPS))


def descriptors(p,radius):
    # Bernoulli uncertainty and distance relative to the context's outermost example.
    return np.column_stack([4*p*(1-p),radius])


def coefficient(ordinary,local,y,z):
    delta=logs(local)-logs(ordinary)
    x=delta[:,None]*np.column_stack([np.ones(len(y)),z])
    baseline=logs(ordinary)+.5*delta
    def objective(b):
        predicted=baseline+x@b
        return (np.logaddexp(0,predicted).sum()-y@predicted+16*(b@b),
                x.T@(expit(predicted)-y)+32*b)
    result=minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def forecast(tag,ids,y,ordinary,regional,champion):
    x,truth,roster,t,q,anchor,original,route,source=geometry.inputs(tag)
    for a,b in ((ids,roster),(y,truth)):
        np.testing.assert_array_equal(a,b)
    geometry.geometry(tag)
    with np.load(geometry.OUT/f"{tag}_geometry.npz") as g:
        np.testing.assert_array_equal(g["train"],t)
        assert g["source_hash"].item()==source
        coords,assign=g["coords"],g["parent_train"]
    fit=KMeans(6,n_init=10,algorithm="lloyd",random_state=441).fit(coords[:len(t)])
    np.testing.assert_array_equal(fit.labels_,assign)
    np.testing.assert_array_equal(fit.predict(coords[len(t):]),route)
    d=fit.transform(coords)
    groups=np.array([s[:4] for s in ids])
    allowed=np.setdiff1d(np.unique(groups[t]),np.unique(groups[anchor]))
    held_groups=np.random.default_rng(441).permutation(allowed)[:len(allowed)//2]
    inner=np.isin(groups[t],held_groups)
    u=t[inner]
    available=np.flatnonzero(~inner)
    assert not np.isin(groups[u],groups[anchor]).any() and not np.isin(groups[u],groups[q]).any()
    regular=native(OUT/f"{tag}_ordinary.npz",x,y,ids,anchor,u)
    local=np.full(len(u),np.nan)
    radii=np.full(len(u),np.nan)
    query_radii=np.full(len(q),np.nan)
    for c in range(6):
        real=np.argsort(d[:len(t),c],kind="stable")[:2048]
        np.testing.assert_array_equal(np.sort(t[real]),original[c])
        pool=available[np.argsort(d[available,c],kind="stable")[:2048]]
        s=np.sort(t[pool])
        assert len(s)==2048 and not np.isin(groups[s],groups[u]).any()
        slots=assign[inner]==c
        local[slots]=native(OUT/f"{tag}_region{c}.npz",x,y,ids,s,u[slots])
        radii[slots]=d[:len(t),c][inner][slots]/d[pool[-1],c]
        query_radii[route==c]=d[len(t):,c][route==c]/d[real[-1],c]
    assert np.isfinite(local).all() and np.isfinite(radii).all() and np.isfinite(query_radii).all()
    raw=descriptors(regular,radii)
    center,scale=raw.mean(0),raw.std(0)
    assert np.all(scale>0)
    z=np.clip((raw-center)/scale,-2,2)
    zq=np.clip((descriptors(ordinary,query_radii)-center)/scale,-2,2)
    rng=np.random.default_rng(442)
    perm=np.arange(len(u))
    for c in range(6):
        idx=np.flatnonzero(assign[inner]==c)
        perm[idx]=rng.permutation(idx)
    empty=np.empty((len(u),0))
    common=coefficient(regular,local,y[u],empty)[0]
    real,null=(coefficient(regular,local,y[u],v) for v in (z,z[perm]))
    design=np.column_stack([np.ones(len(q)),zq])
    delta=logs(regional)-logs(ordinary)
    recover=[]
    for coef in (real,null):
        shift=(design@coef-common)*delta
        recover.append(expit(shift))
    before=np.full(len(q),.5)
    p,shuffled=(replay(champion[q],before,b,.5,EPS) for b in recover)
    summary=dict(calibration_rows=len(u),calibration_bookings=len(held_groups),constant=common+.5,
                 fitted=real.tolist(),shuffled=null.tolist(),calibration_counts=np.bincount(assign[inner],minlength=6).tolist())
    return q,before,recover[0],p,shuffled,summary


def main():
    torch.set_num_threads(1)
    ids,y,champ,known,late=load_crossed_region()
    n=len(y)
    contexts=list(representation_contexts(ids,n,known))
    oof=np.full((2,n),np.nan)
    report=dict(reference=59326492,folds={},
                method="Within each outer fold, keep the frozen geometry and ordinary 2048-anchor model. Reserve half of the outer training bookings disjoint from every ordinary anchor. Refill each regional 2048-person expert from the remaining bookings by distance and predict all held calibration bookings. Fit a constant retrieval coefficient and a varying coefficient from ordinary uncertainty and normalized centroid distance, using identical L2 penalties. Transfer half the varying-minus-constant correction to the scored full-support model. Shuffle both descriptors together within calibration regions for a control.",
                gate="Require gains against both champion and shuffled-descriptor control across five held-booking folds, plus nonnegative late accuracy or three improved folds.")
    for k in (4,0,1,2,3,"full"):
        tag="full" if k=="full" else f"fold{k}"
        q,ordinary,regional=contexts[-1 if k=="full" else k]
        held,before,after,p,null,summary=forecast(tag,ids,y,ordinary,regional,champ)
        np.testing.assert_array_equal(q,held)
        if k=="full":
            report["full"]=summary
            report["changed_vs_59326492"]=int(((p>=.5)!=(champ[q]>=.5)).sum())
            freeze(ids[q],champ[q],before,after,p,report,version="rank_first_tabicl_nested_reliability")
            return
        oof[:,q]=[p,null]
        obs=np.isfinite(oof[0])
        report["folds"][k]=dict(summary,delta=comparison(y[q],champ[q],p))
        report["all"]=comparison(y[obs],champ[:n][obs],oof[0,obs])
        report["control"]=comparison(y[obs],oof[1,obs],oof[0,obs])
        report["later"]=comparison(y[late],champ[:n][late],oof[0,late])
        report["status"]="running"
        if k==3:
            np.testing.assert_array_equal(obs,known)
            positive=sum(v["delta"]["net"]>0 for v in report["folds"].values())
            good=min(report[a]["net"] for a in ("all","control"))>0 and (report["later"]["net"]>=0 or positive>=3)
            report["status"]="eligible" if good else "retired"
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(tag,report["all"]["net"],report["control"]["net"],report["status"],flush=True)
        if report["status"]=="retired":
            return


if __name__=="__main__":
    for folder in (OUT,REPORT):
        folder.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
