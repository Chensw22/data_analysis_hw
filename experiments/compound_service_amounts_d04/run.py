"""Test integer-valued bills as rounded sums of a Poisson number of gamma purchases."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, gammainc, gammaincc, logsumexp
from scipy.stats import poisson
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.error_coverage_d04.run import panels
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_crossed_region

OUT=ART/"compound_service_amounts_d04"
REPORT=ROOT/"reports"/OUT.name
FEES=["RoomService","FoodCourt","ShoppingMall","Spa","VRDeck"]
MASS=32


def gamma_mass(integer,shape,scale):
    # Map positive latent spending to a positive integer by rounding upward.
    left=(integer-1)/scale
    right=integer/scale
    cdf=gammainc(shape,right)-gammainc(shape,left)
    survival=gammaincc(shape,left)-gammaincc(shape,right)
    return np.maximum(np.maximum(cdf,survival),1e-290)


def count_law(intensity):
    n=np.arange(1,int(poisson.ppf(1-1e-13,intensity))+1)
    weights=poisson.pmf(n,intensity)/(-np.expm1(-intensity))
    assert (weights>0).all() and abs(weights.sum()-1)<2e-10
    return n,weights/weights.sum()


def likelihoods(bills,intensity,mean_positive,shape):
    n,weights=count_law(intensity)
    en=weights@n
    jump=mean_positive/en
    variance_n=weights@((n-en)**2)
    variance=jump**2*(en/shape+variance_n)
    single_shape=mean_positive**2/variance
    single_scale=variance/mean_positive
    # Both continuous positive amounts have exactly equal means and variances before rounding.
    np.testing.assert_allclose(single_shape*single_scale, en*jump)
    np.testing.assert_allclose(single_shape*single_scale**2, variance)
    logs=np.log(gamma_mass(bills[:,None],n[None,:]*shape,jump/shape))
    compound=logsumexp(logs+np.log(weights),axis=1)
    matched=np.log(gamma_mass(bills,single_shape,single_scale))
    return compound,matched


def estimate(values,global_values,prior_shape=None):
    observed=values[np.isfinite(values)]
    positive=observed[observed>0]
    pool=global_values[np.isfinite(global_values)]
    global_positive=pool[pool>0]
    base_use=(len(global_positive)+.5)/(len(pool)+1)
    prob=(len(positive)+MASS*base_use)/(len(observed)+MASS)
    intensity=-np.log1p(-prob)
    mean=(np.sum(positive-.5)+MASS*np.mean(global_positive-.5))/(len(positive)+MASS)
    distinct,freq=np.unique(positive,return_counts=True)
    center=np.log(1. if prior_shape is None else prior_shape)
    def objective(log_shape):
        total=likelihoods(distinct,intensity,mean,np.exp(log_shape))[0]
        return float(-freq@total+4*(log_shape-center)**2)
    shape=minimize_scalar(objective,method="bounded",bounds=(np.log(.08),np.log(40)),options={"xatol":1e-4})
    assert shape.success and mean>0 and intensity>0
    return intensity,mean,np.exp(shape.x)


def predict_fee(tag,t,q,y,fees,origin,awake,mixed):
    parent=[]
    for target in (0,1):
        labels=t[(y[t]==target)&awake[t]]
        parent.append([estimate(fees[labels,i],fees[labels,i]) for i in range(5)])
    qualified=q[mixed[q]]
    result=np.zeros((len(qualified),2,2))
    active=fees[qualified]>0
    for g in np.unique(origin[qualified]):
        rows=np.flatnonzero(origin[qualified]==g)
        for target in (0,1):
            labels=t[(y[t]==target)&awake[t]]
            local=labels[origin[labels]==g]
            for i in range(5):
                sel=rows[active[rows,i]]
                if not len(sel):
                    continue
                intensity,mean,shape=estimate(fees[local,i],fees[labels,i],parent[target][i][2])
                bills=fees[qualified[sel],i]
                result[sel,target,:]+=np.column_stack(likelihoods(bills,intensity,mean,shape))
    assert np.isfinite(result).all() and np.all(active.sum(1)>=2)
    return qualified,result,active.sum(1)


def main():
    ids,y,champ,known,late=load_crossed_region()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/f"data/official/{part}.csv",
                     usecols=["PassengerId","HomePlanet","CryoSleep",*FEES]) for part in ("train","test")],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    fees=frame[FEES].to_numpy()
    origin=frame.HomePlanet.fillna("?").to_numpy(str)
    awake=~frame.CryoSleep.eq(True).to_numpy()
    mixed=(np.any(fees[:,[0,3,4]]>0,axis=1)&np.any(fees[:,[1,2]]>0,axis=1)&awake)
    assert np.all(fees[np.isfinite(fees)]==np.floor(fees[np.isfinite(fees)]))
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        fold,hold,group=z["folds"][0,:n],z["reserved"][:n],z["group"]
    _,old,new=panels(ids,y,champ,known)
    votes=np.column_stack([old,*[v>=.5 for v in new.values()]])
    unanimous=np.zeros(n,bool)
    unanimous[known]=(votes==votes[:,:1]).all(1)
    scores=np.full(n,np.nan)
    report=dict(reference=59326492,folds={},
                method="In each binary class and origin, infer the Poisson purchase intensity from the fraction of awake or unspecified passengers with observed positive spending for a service. Infer the gamma jump mean from the observed positive amounts and fit its shape by rounded-amount likelihood with shrinkage. Compare the positive compound amount with a single rounded gamma of identical pre-rounding mean and variance and identical observed-use frequency. Add a quarter of the class likelihood-ratio difference divided by the square root of the number of positive services. Score only mixed personal and retail spenders.",
                gate="Require a five-fold accuracy gain, positive held-class log predictive mass gain over the moment-matched gamma, and a nonnegative late fold or at least three improved folds.")
    for k in (4,0,1,2,3,"full"):
        tag="full" if k=="full" else f"fold{k}"
        t=np.arange(n) if k=="full" else np.flatnonzero(~hold&(fold!=k))
        q=np.arange(n,len(ids)) if k=="full" else np.flatnonzero(known&(fold==k))
        assert not np.isin(group[t],group[q]).any()
        path=OUT/f"{tag}.npz"
        if not path.exists():
            sel,ll,counts=predict_fee(tag,t,q,y,fees,origin,awake,mixed)
            np.savez_compressed(path,ids=ids[sel],q=sel,train=ids[t],labels=y[t],ll=ll,counts=counts)
        with np.load(path) as a:
            sel=q[mixed[q]]
            for key,v in (("q",sel),("ids",ids[sel]),("train",ids[t]),("labels",y[t])):
                np.testing.assert_array_equal(a[key],v)
            ll,counts=a["ll"],a["counts"]
        ratio=ll[:,1]-ll[:,0]
        shift=np.zeros(len(q))
        shift[mixed[q]]=(ratio[:,0]-ratio[:,1])/np.sqrt(counts)
        before=np.full(len(q),.5)
        after=expit(shift)
        score=replay(champ[q],before,after,.25,1e-7)
        if k=="full":
            report["changed_vs_59326492"]=int(((score>=.5)!=(champ[q]>=.5)).sum())
            freeze(ids[q],champ[q],before,after,score,report,version="rank_first_compound_service_amounts",weight=.25)
            return
        scores[q]=score
        true_ll=ll[np.arange(len(sel)),y[sel].astype(int)]
        report["folds"][k]=dict(delta=comparison(y[q],champ[q],score),mixed=len(sel),
                                held_log_mass_gain=float(np.sum(true_ll[:,0]-true_ll[:,1])))
        print(tag,report["folds"][k]["delta"]["net"],flush=True)
        if k==3:
            np.testing.assert_array_equal(np.isfinite(scores),known)
            for name,rows in (("all",known),("later",late),("mixed",known&mixed[:n]),("unanimous",unanimous)):
                report[name]=comparison(y[rows],champ[:n][rows],scores[rows])
            gain=sum(v["held_log_mass_gain"] for v in report["folds"].values())
            positive=sum(v["delta"]["net"]>0 for v in report["folds"].values())
            good=report["all"]["net"]>0 and gain>0 and (report["later"]["net"]>=0 or positive>=3)
            report.update(held_log_mass_gain=gain,status="eligible" if good else "retired")
            (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
            if not good:
                return


if __name__=="__main__":
    for folder in (OUT,REPORT):
        folder.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
