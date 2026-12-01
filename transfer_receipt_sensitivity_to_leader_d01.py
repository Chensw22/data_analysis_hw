"""Evaluate incremental information from receipt interventions on top of the actual sixth decision."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from inventory_support_model_disagreements_d01 import OUT as HISTORY
from learn_receipt_distance_from_outcomes_d01 import OUT as KERNEL, TAGS
from regularize_local_receipt_sensitivity_d01 import OUT as NETWORK
from six_scored_releases_d01 import load

OUT=ART/'dec01_transfer_receipt_sensitivity_to_leader'
REPORT=ROOT/'reports/nov23_matched_learning_curve/transfer_receipt_sensitivity_to_leader_d01.json'


def fit_offset(x,offset,y,t,q):
    center=x[t].mean(0)
    z=((x-center)/np.maximum(x[t].std(0),.05)).clip(-6,6)
    z=np.column_stack([np.ones(len(z)),z])
    learn=z[t]
    def objective(beta):
        score=offset[t]+learn@beta
        loss=(np.logaddexp(0,score)-y[t]*score).sum()+8*(beta@beta)
        return loss,learn.T@(expit(score)-y[t])+16*beta
    fit=minimize(objective,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B')
    if not fit.success:
        raise ValueError(fit.message)
    return offset[q]+z[q]@fit.x


def run():
    ids,y,base,known,later,six,_=load()
    n=len(y)
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/name) for name in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId,ids)
    g=f.PassengerId.str[:4].to_numpy()
    paid=f[FEES].gt(0).any(axis=1).to_numpy()
    active=f[FEES].gt(0).sum(axis=1).to_numpy()
    with np.load(HISTORY/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        quiet=six&~z['votes'].any(1)
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        conf=z['conf']
    early=np.r_[known&~later,np.zeros(len(ids)-n,bool)]
    assert not np.isin(g[:n][early[:n]],g[:n][later]).any()
    wrong=y!=base[:n]
    direction=np.where(base,-1.,1.)
    offset=-conf
    def stats(v):
        areas=dict(all=known,shared=known&six[:n],quiet=known&quiet[:n],late=known&later)
        return {key:count(v[:n],m,wrong) for key,m in areas.items()}|{'test':int(v[n:].sum())}
    results={}
    plans=[]
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        with np.load(KERNEL/f'{tag}.npz') as a,np.load(NETWORK/f'{tag}.npz') as z:
            np.testing.assert_array_equal(ids,a['ids'])
            np.testing.assert_array_equal(ids,z['ids'])
            np.testing.assert_array_equal(a['fold'],z['fold'])
            fold=a['fold']
            k=a['scores']*direction[:,None]
            m=logit(z['scores'].clip(.001,.999))*direction[:,None]
        basic=np.c_[base,conf,k[:,0],m[:,0],active]
        control=np.c_[basic,k[:,3]-k[:,0],m[:,1]-m[:,0]]
        delta=np.c_[k[:,1]-k[:,0],k[:,2]-k[:,0],m[:,2]-m[:,0],m[:,3]-m[:,0]]
        actual=np.c_[basic,delta]
        combined=np.c_[control,delta]
        scores=np.empty((len(ids),4))
        inner=allocation(g,tag+'offset-review',4)
        for h in range(4):
            for j in range(4):
                t=np.flatnonzero(early&(fold==h)&(inner!=j))
                q=np.flatnonzero((fold==h)&(inner==j))
                assert not np.isin(g[t],g[q]).any()
                for i,features in enumerate((basic,control,actual,combined)):
                    scores[q,i]=fit_offset(features,offset,wrong,t,q)
        prior,sham,proposed,all_signals=(scores>0).T
        shift=(delta[:,0]>0)&(delta[:,2]>0)
        rules=dict(all_evidence=paid&all_signals, actual_only=paid&proposed,
                   beyond_controls=paid&all_signals&proposed&~sham&~prior,
                   same_direction=paid&proposed&all_signals&shift)
        plans.append(rules)
        results[tag]=dict(actions={key:stats(v) for key,v in rules.items()},
            brier=np.mean((expit(scores[:n][known])-wrong[known,None])**2,axis=0).tolist())
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=scores,**rules)
    results['repeated']={key:stats(np.stack([r[key] for r in plans]).sum(0)>=2) for key in plans[0]}
    REPORT.write_text(json.dumps(dict(reference=59194640,results=results,method=
        'Predict incumbent error with its fixed historical confidence as a log-odds offset. Compare '
        'ordinary raw models; matched rotated/random interventions; actual learned metric and neural '
        'perturbations; and both. Within each raw-model outer holdout use only other early whole bookings '
        'for all readout fitting. Late orders never fit the readout; original raw network and metric '
        'have their own outer training splits. Historical threshold and champion selection reused local labels.'
    ),indent=2)+'\n')
    print(results['repeated'])


if __name__=='__main__':
    with threadpool_limits(1):
        run()
