"""Marginalize partitions of learned passenger geometry when estimating bill exceptions."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import expit,logit,logsumexp
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.error_coverage_d04.run import panels
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_crossed_region

OUT=ART/"receipt_partition_posterior_d04"
REPORT=ROOT/"reports"/OUT.name
SITES,WEIGHTS=np.polynomial.hermite.hermgauss(15)
SHIFTS=SITES*np.sqrt(2)
LOG_WEIGHTS=np.log(WEIGHTS/np.sqrt(np.pi))


def arrays(ids):
    f=pd.concat([pd.read_csv(ROOT/f"data/official/{part}.csv",usecols=["PassengerId","HomePlanet","RoomService","FoodCourt","ShoppingMall","Spa","VRDeck"])
                 for part in ("train","test")],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId,ids)
    p=f[["RoomService","Spa","VRDeck"]].fillna(0).to_numpy()
    r=f[["FoodCourt","ShoppingMall"]].fillna(0).max(axis=1).to_numpy()
    mx=p.max(axis=1)
    eligible=(mx>0)&(mx>r)
    strata=np.array([f"{g}/{j}/{int(b>0)}" for g,j,b in zip(f.HomePlanet.fillna("?"),p.argmax(axis=1),r)])
    return eligible,strata


def node(train,query,depth,z,x,obs,pred,rng):
    total=LOG_WEIGHTS+obs[:,train].sum(axis=1)
    stop=logsumexp(total,axis=1)
    at_node=(np.exp(total-stop[:,None])@pred[query].T)
    if depth==5 or len(train)<48:
        return stop,at_node
    projection=rng.standard_normal(z.shape[1])
    a=z[train]@projection
    cutoff=np.median(a)
    left=a<=cutoff
    if min(left.sum(),(~left).sum())<24:
        return stop,at_node
    query_left=x[query]@projection<=cutoff
    child=np.empty_like(at_node)
    child_evidence=[]
    for tr,qq in ((left,query_left),(~left,~query_left)):
        ll,pr=node(train[tr],query[qq],depth+1,z,x,obs,pred,rng)
        child_evidence.append(ll)
        child[:,qq]=pr
    split=sum(child_evidence)
    evidence=np.logaddexp(stop,split)-np.log(2)
    choose_stop=expit(stop-split)
    return evidence,choose_stop[:,None]*at_node+(1-choose_stop[:,None])*child


def forecast(tag,t,q,ids,y,parent,eligible,cell):
    source=ART/"tabicl_hierarchical_regions_d04"/f"{tag}_geometry.npz"
    if not source.is_file():
        from experiments.tabicl_hierarchical_regions_d04 import worker
        worker.geometry(tag)
    with np.load(source) as z:
        np.testing.assert_array_equal(z["train"],t)
        np.testing.assert_array_equal(z["q"],q)
        xy=z["coords"]
        anchor=z["anchor"]
        np.testing.assert_array_equal(z["ids"],ids[q])
    with np.load(ART/"tabicl_support_prevalence_d04"/f"{tag}_teacher.npz") as z:
        np.testing.assert_array_equal(z["train"],ids[t])
        np.testing.assert_array_equal(z["support"],ids[t])
        teacher=z["scores"]
    g=np.array([a[:4] for a in ids])
    assert not np.isin(g[q],g[t]).any()
    donor=np.flatnonzero(eligible[t]&~np.isin(g[t],g[anchor]))
    # Select one eligible passenger per booking through a label-independent shuffle.
    order=np.random.default_rng(441).permutation(donor)
    _,first=np.unique(g[t[order]],return_index=True)
    donor=np.sort(order[first])
    assert len(np.unique(g[t[donor]]))==len(donor)
    rr=t[donor]
    rng=np.random.default_rng(7741)
    perm=np.arange(len(rr))
    for code in np.unique(cell[rr]):
        ix=np.flatnonzero(cell[rr]==code)
        perm[ix]=rng.permutation(ix)
    np.testing.assert_array_equal(cell[rr][perm],cell[rr])
    eta=logit(np.clip(teacher[donor],1e-7,1-1e-7))[:,None]+SHIFTS
    likelihood=-np.logaddexp(0,-eta*(2*y[rr,None].astype(int)-1))
    obs=np.stack([likelihood,likelihood[perm]])
    query=np.flatnonzero(eligible[q])
    pred=expit(logit(np.clip(parent[q[query]],1e-7,1-1e-7))[:,None]+SHIFTS)
    total=LOG_WEIGHTS+likelihood.sum(0)
    stationary=pred@np.exp(total-logsumexp(total))
    values=[]
    for rep in range(32):
        _,p=node(np.arange(len(rr)),np.arange(len(query)),0,xy[donor],xy[len(t):][query],
                 obs,pred,np.random.default_rng(441+rep))
        values.append(p)
    means=np.mean(values,axis=0)
    assert means.shape==(2,len(query)) and np.isfinite(means).all()
    base,real,control=np.full((3,len(q)),.5)
    base[query],real[query],control[query]=stationary,means[0],means[1]
    return rr,base,real,control


def main():
    ids,y,champ,known,late=load_crossed_region()
    n=len(y)
    eligible,cell=arrays(ids)
    _,old,new=panels(ids,y,champ,known)
    votes=np.column_stack([old,*[v>=.5 for v in new.values()]])
    unanimous=np.zeros(n,bool);unanimous[known]=(votes==votes[:,:1]).all(1)
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        folds,reserved=z["folds"][0,:n],z["reserved"][:n]
    oof=np.full((2,n),np.nan)
    report=dict(reference=59326492,folds={},
                method="For passengers whose largest personal charge exceeds their largest retail charge, use one training passenger per booking outside the geometry anchors. Predict local deviations from the inner held-booking CatBoost risk using 32 balanced random-projection trees on the frozen 32-component TabICL coordinates. At each node average a common intercept and its two recursively fitted children by their marginal Bernoulli likelihood, with a standard normal prior and equal stop/split odds. Apply half the tree-versus-global log odds contrast to the scored parent. Control displaces paired labels and teacher risks within origin, dominant service and retail-use groups while keeping tree topology fixed.",
                gate="Require five-fold accuracy above the scored parent and the displaced control and nonnegative late accuracy or three improved folds.")
    for k in (4,0,1,2,3,"full"):
        tag="full" if k=="full" else f"fold{k}"
        t=np.arange(n) if k=="full" else np.flatnonzero(~reserved&(folds!=k))
        q=np.arange(n,len(ids)) if k=="full" else np.flatnonzero(known&(folds==k))
        rr,before,after,shuffled=forecast(tag,t,q,ids,y,champ,eligible,cell)
        pred=replay(champ[q],before,after,.5,1e-7)
        placebo=replay(champ[q],before,shuffled,.5,1e-7)
        np.savez_compressed(OUT/f"{tag}.npz",ids=ids[q],q=q,donors=ids[rr],labels=y[rr],
                            before=before,after=after,shuffled=shuffled,p=pred,placebo=placebo)
        if k=="full":
            report["changed_vs_59326492"]=int(((pred>=.5)!=(champ[q]>=.5)).sum())
            freeze(ids[q],champ[q],before,after,pred,report,version="rank_first_personal_receipt_partition")
            return
        report["folds"][k]=dict(donors=len(rr),eligible=int(eligible[q].sum()),delta=comparison(y[q],champ[q],pred))
        oof[:,q]=[pred,placebo]
        if k==3:
            np.testing.assert_array_equal(np.isfinite(oof[0]),known)
            for name,m in (("all",known),("later",late),("unanimous",unanimous),("target",eligible[:n]&known)):
                report[name]=comparison(y[m],champ[:n][m],oof[0,m])
            report["control"]=comparison(y[known],oof[1,known],oof[0,known])
            positive=sum(f["delta"]["net"]>0 for f in report["folds"].values())
            pass_gate=min(report[key]["net"] for key in ("all","control"))>0 and (report["later"]["net"]>=0 or positive>=3)
            report["status"]="eligible" if pass_gate else "retired"
            (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
            print(report["status"],report["all"]["net"],report["control"]["net"],flush=True)
            if not pass_gate:
                return


if __name__=="__main__":
    for d in (OUT,REPORT):
        d.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
