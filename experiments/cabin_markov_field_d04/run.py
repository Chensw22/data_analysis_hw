"""Infer a persistent two-state cabin effect for sleeping Earth passengers from other cabins."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit, logsumexp, softmax
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_crossed_region

OUT = ART/"cabin_markov_field_d04"
REPORT = ROOT/"reports"/OUT.name
AMPLITUDES = np.array([0., .5,.5,.5,.5, 1.,1.,1.,1.])
RHO = np.exp(-1/np.array([1., 8,32,128,512, 8,32,128,512]))
PRIOR = np.array([1/3, *([1/12]*8)])


def filter_field(em, rho):
    length, count, _ = em.shape
    incoming = np.empty((length,count))
    current = np.full(count,.5)
    evidence = np.zeros(count)
    for j, (minus,plus) in enumerate(em.transpose(0,2,1)):
        incoming[j] = current
        u = np.log1p(-current)+minus
        v = np.log(current)+plus
        denom = np.logaddexp(u,v)
        evidence += denom
        current = .5+rho*(np.exp(v-denom)-.5)
    return incoming,evidence


def posterior(em, rho, prior):
    left, full = filter_field(em,rho)
    right, reverse_full = filter_field(em[::-1],rho)
    np.testing.assert_allclose(full,reverse_full,rtol=1e-9,atol=1e-9)
    plus = expit(logit(left)+logit(right[::-1]))
    removed = np.logaddexp(np.log(plus)+em[:,:,1], np.log1p(-plus)+em[:,:,0])
    hyp = softmax(np.log(prior)+full-removed,axis=1)
    return plus,hyp


def check():
    # Enumerate every latent state path independently for a four-cabin example.
    rng = np.random.default_rng(441)
    em = rng.normal(scale=.3,size=(4,3,2))
    rho, priors = np.array([.1,.6,.92]),np.array([.2,.3,.5])
    plus, hyp = posterior(em,rho,priors)
    worst = 0.
    for j in range(len(em)):
        m = np.zeros((3,2))
        for v in itertools.product((0,1),repeat=len(em)):
            p = .5*priors.copy()
            for k,s in enumerate(v):
                if k:
                    p *= (1+rho*(1 if v[k-1]==s else -1))/2
                if k!=j:
                    p *= np.exp(em[k,:,s])
            m[:,v[j]] += p
        for measured,exact in ((plus[j],m[:,1]/m.sum(1)),(hyp[j],m.sum(1)/m.sum())):
            worst=max(worst,float(np.max(abs(measured-exact))))
    assert worst < 1e-12
    return worst


def roster(ids):
    manifest = pd.concat([pd.read_csv(ROOT/f"data/official/{kind}.csv",
                          usecols=["PassengerId","Cabin","HomePlanet","CryoSleep"]) for kind in ("train","test")])
    np.testing.assert_array_equal(manifest.PassengerId.to_numpy(),ids)
    berth = manifest.Cabin.str.extract(r"^([A-Z])/(\d+)/([PS])$")
    cell = pd.to_numeric(berth[1]).fillna(-1).to_numpy(int)
    lane = (berth[0]+berth[2]).fillna("?").to_numpy(str)
    eligible = (manifest.HomePlanet.eq("Earth") & manifest.CryoSleep.eq(True)).to_numpy() & (cell>=0)
    return cell,lane,eligible


def passage(cell, labels, teacher, weight, length):
    off = logit(np.clip(teacher,1e-6,1-1e-6))
    # Center average teacher error in each lane before inferring spatial dependence.
    def derivative(b):
        return np.sum(weight*(expit(off+b)-labels))+b
    center=brentq(derivative,-40.,40.)
    sign = 2*labels.astype(float)-1
    em=np.zeros((length,len(RHO),2))
    for i,direction in enumerate((-1,1)):
        logits=(off[:,None]+center+direction*AMPLITUDES)*sign[:,None]
        np.add.at(em[:,:,i],cell,-weight[:,None]*np.logaddexp(0,-logits))
    return em


def marginal(parent, position, state, models):
    p0, p1 = (expit(logit(np.clip(parent,1e-7,1-1e-7))[:,None]+s*AMPLITUDES) for s in (-1,1))
    w = models[position]
    mixture = state[position]
    stationary = (w*(p0+p1)/2).sum(1)
    inferred = (w*((1-mixture)*p0+mixture*p1)).sum(1)
    return stationary, inferred


def main():
    ids,y,champ,known,late = load_crossed_region()
    n = len(y)
    cell,lane,eligible = roster(ids)
    group = np.array([s[:4] for s in ids])
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as design:
        np.testing.assert_array_equal(ids,design["ids"])
        folds,hold = design["folds"][0,:n],design["reserved"][:n]
    out=np.full((2,n),np.nan)
    report=dict(reference=59326492, folds={}, exact_enumeration_error=check(),
                method="On sleeping Earth passengers, train a two-state hidden Markov model independently along each deck and side. Bernoulli emissions use the out-of-booking CatBoost probability plus a centered lane intercept and state shift. Weight each training party once per lane. Average over a zero-effect model and shifts of 0.5 or 1 log odds with correlation lengths 8, 32, 128 or 512 cabins. Exclude all training emissions from the query's own cabin in both state inference and hyperparameter weights. Compare against stationary states and a half-lane displacement of the entire training evidence. Transfer half of the inferred versus stationary log odds.",
                gate="Export only when five-fold accuracy beats both the scored parent and the displaced-field control, and the late fold is nonnegative or at least three folds are positive.")
    for k in (4,0,1,2,3,"full"):
        tag="full" if k=="full" else f"fold{k}"
        train=np.arange(n) if k=="full" else np.flatnonzero((folds!=k)&~hold)
        q=np.arange(n,len(ids)) if k=="full" else np.flatnonzero(known&(folds==k))
        assert not np.isin(group[q],group[train]).any()
        with np.load(ART/"tabicl_support_prevalence_d04"/f"{tag}_teacher.npz") as teacher:
            np.testing.assert_array_equal(teacher["support"],ids[train])
            np.testing.assert_array_equal(teacher["train"],ids[train])
            risk=teacher["scores"]
        before,after,control_before,control_after=np.full((4,len(q)),.5)
        for name in np.unique(lane[q][eligible[q]]):
            ix=np.flatnonzero((lane[q]==name)&eligible[q])
            sel=np.flatnonzero((lane[train]==name)&eligible[train])
            if not len(sel):
                continue
            t=train[sel]
            _,inv,count=np.unique(group[t],return_inverse=True,return_counts=True)
            length=1+int(cell[lane==name].max())
            emissions=passage(cell[t],y[t],risk[sel],1/count[inv],length)
            positions=cell[q[ix]]
            state,hyp=posterior(emissions,RHO,PRIOR)
            before[ix],after[ix]=marginal(champ[q[ix]],positions,state,hyp)
            shifted=np.roll(emissions,length//2,axis=0)
            shifted_state,shifted_hyp=posterior(shifted,RHO,PRIOR)
            control_before[ix],control_after[ix]=marginal(champ[q[ix]],positions,shifted_state,shifted_hyp)
        p=replay(champ[q],before,after,.5,1e-7)
        placebo=replay(champ[q],control_before,control_after,.5,1e-7)
        np.savez_compressed(OUT/f"{tag}.npz", ids=ids[q],q=q,train=ids[train],before=before,after=after,
                            control_before=control_before,control_after=control_after,p=p,placebo=placebo)
        if k=="full":
            report["changed_vs_59326492"]=int(((p>=.5)!=(champ[q]>=.5)).sum())
            freeze(ids[q],champ[q],before,after,p,report,version="rank_first_sleeping_earth_cabin_markov")
            return
        report["folds"][k]=dict(delta=comparison(y[q],champ[q],p),eligible=int(eligible[q].sum()))
        out[:,q]=[p,placebo]
        if k==3:
            np.testing.assert_array_equal(np.isfinite(out[0]),known)
            report["all"]=comparison(y[known],champ[:n][known],out[0,known])
            report["control"]=comparison(y[known],out[1,known],out[0,known])
            report["later"]=comparison(y[late],champ[:n][late],out[0,late])
            positive=sum(s["delta"]["net"]>0 for s in report["folds"].values())
            passed=min(report[x]["net"] for x in ("all","control"))>0 and (report["later"]["net"]>=0 or positive>=3)
            report["status"]="eligible" if passed else "retired"
            (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
            print(report["status"], report["all"]["net"], report["control"]["net"])
            if not passed:
                return


if __name__=="__main__":
    for folder in (OUT,REPORT):
        folder.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
