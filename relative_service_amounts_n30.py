"""Estimate service-specific spending contrasts after removing each passenger's common bill level."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.linalg import helmert
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count,tree
from audit_remaining_mixed_receipt_votes_n30 import populations
from four_tied_releases_n30 import data
from joint_split_search_n30 import OUT as SEARCH
from paired_view_interactions_n28 import matrices

OUT=ART/'nov30_relative_service_amounts'
REPORT=ROOT/'reports/nov23_matched_learning_curve/relative_service_amounts_n30.json'


def contrasts(x,logfees,rows):
    """A passenger's unobserved common spending level cancels in every within-receipt difference."""
    bank=[];delta=[];weights=[]
    positive=np.isfinite(logfees)
    nitems=positive.sum(1)
    for i,j in combinations(range(5),2):
        t=rows[positive[rows,i]&positive[rows,j]]
        if len(t):
            design=np.zeros((len(t),5,x.shape[1]))
            design[:,i]=x[t]
            design[:,j]=-x[t]
            bank.append(design.reshape(len(t),-1))
            delta.append(logfees[t,i]-logfees[t,j])
            weights.append(2/(nitems[t]*(nitems[t]-1)))
    a=np.concatenate(bank);d=np.concatenate(delta);w=np.concatenate(weights)
    def loss(beta):
        e=a@beta-d
        magnitude=np.hypot(1,e)
        return w@(magnitude-1)+3*beta@beta,a.T@(w*e/magnitude)+6*beta
    opt=minimize(loss,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':300,'ftol':1e-9})
    if not opt.success:raise RuntimeError(opt.message)
    return opt.x.reshape(5,-1).T


def log_likelihood(x,values,active,coef,cal,q):
    # For each set of recorded purchases, use m-1 orthogonal log contrasts.
    # A scalar multiplication of all recorded amounts cancels within this space.
    res=np.where(np.isfinite(values),values,0.)-x@coef
    result=np.zeros(len(q))
    for pattern in np.unique(active[q],axis=0):
        items=np.flatnonzero(pattern)
        if len(items)<2:continue
        use=cal[active[cal][:,items].all(1)]
        dest=np.flatnonzero((active[q]==pattern).all(1))
        basis=helmert(len(items),full=False).T
        train=res[use][:,items]@basis
        loc=train.sum(0)/(len(use)+12)
        diff=train-loc
        cov=(diff.T@diff+20*4*np.eye(len(items)-1))/(len(use)+20)
        obs=res[q[dest]][:,items]@basis-loc
        dist=np.sum(np.linalg.solve(cov,obs.T).T*obs,axis=1)
        result[dest]=-.5*np.linalg.slogdet(cov)[1]-.5*(5+len(items)-1)*np.log1p(dist/5)
    return result


def design(f):
    reg,_,berth,party=matrices(f)
    cab=f.Cabin.str.split('/',expand=True)
    cat=pd.get_dummies(pd.DataFrame({'origin':f.HomePlanet,'deck':cab[0],'route':f.Destination}).astype('string').fillna('?'),dtype=float)
    age=f.Age.fillna(28).to_numpy()
    x=np.c_[np.ones(len(f)),cat,age/40,np.maximum(age[:,None]-[13,22,40],0)/35,
            f.Age.isna(),f.VIP.eq(True),pd.to_numeric(cab[1]).fillna(0)/1500]
    fees=f[FEES].to_numpy()
    active=fees>0
    logfees=np.full(fees.shape,np.nan)
    np.log(fees,where=active,out=logfees)
    level=np.nansum(logfees,axis=1)/active.sum(1).clip(1)
    prior=np.c_[reg,berth,party,active,np.isnan(fees),level,np.log1p(np.nansum(fees,axis=1))]
    return x,logfees,active,prior


def fit(x,values,active,prior,y,g,t,q):
    parts=[]
    for a,b in GroupKFold(2,shuffle=True,random_state=39421).split(t,groups=g[t]):
        grow,cal=t[a],t[b]
        assert not np.isin(g[grow],g[np.r_[cal,q]]).any() and not np.isin(g[cal],g[q]).any()
        baseline=tree().fit(prior[grow],y[grow]).predict(prior[q],raw_score=True)
        flat=np.ones((len(x),1))
        common=contrasts(x,values,grow)
        scores=np.zeros((len(q),3))
        for value in (False,True):
            learn=grow[y[grow]==value];bank=cal[y[cal]==value]
            choices=[(flat,contrasts(flat,values,learn)),(x,common),(x,contrasts(x,values,learn))]
            for j,(context,coef) in enumerate(choices):
                scores[:,j]+=(1 if value else -1)*log_likelihood(context,values,active,coef,bank,q)
        parts.append(np.c_[baseline,baseline[:,None]+scores])
    return np.stack(parts,axis=1)


def run():
    f,y,_,ids,folds,conf,base,masks,solo,same=data();n=len(y)
    x,values,active,prior=design(f)
    g=f.PassengerId.str[:4].to_numpy()
    mixed=active[:,[1,2]].any(1)&active[:,[0,3,4]].any(1)
    scope,repeated=populations(f,y,ids,folds,conf,base,solo,same)
    remaining=scope&~repeated.any(1)
    assert (remaining&y).sum()==178 and (remaining&~y).sum()==1912
    idx=pd.Index(ids);OUT.mkdir(exist_ok=True)
    decisions={};report={}
    for tag,fold in folds.items():
        scores=np.full((len(ids),2,4),np.nan)
        for k in range(8):
            t=np.flatnonzero(fold!=k)
            with np.load(SEARCH/f'{tag}_{k}.npz') as z:q=idx.get_indexer(z['ids'])
            assert (q>=0).all() and not np.isin(g[t],g[q]).any()
            np.testing.assert_array_equal(q[q<n],np.flatnonzero(fold==k))
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                raw=fit(x,values,active,prior,y,g,t,q)
                np.savez_compressed(path,ids=ids[q],t=t,labels=y[t],scores=raw)
            with np.load(path) as z:
                for key,v in [('ids',ids[q]),('t',t),('labels',y[t])]:np.testing.assert_array_equal(z[key],v)
                scores[q]=z['scores']
        assert np.isfinite(scores).all()
        b=base[tag];signed=scores*np.where(b,-1.,1.)[:,None,None]
        p,flat,common,specific=signed.mean(1).T
        both=(specific>0)&(common>0)
        region=(active.sum(1)>=2)&same[tag]
        rules=dict(direct=specific>0,common_support=both,allocation_crossing=both&(p<=0),
                   context_crossing=both&(flat<=0),corrected_margin=both&(np.minimum(common,specific)-flat>conf),
                   class_context_only=(specific>0)&(specific-np.maximum(flat,common)>conf))
        decisions[tag]={k:flag&region for k,flag in rules.items()}
    decisions['repeat']={k:v&decisions['ordered'][k]&(base['random']==base['ordered']) for k,v in decisions['random'].items()}
    for tag,plans in decisions.items():
        t='random' if tag=='repeat' else tag
        table={}
        for k,v in plans.items():
            zones=dict(all=masks[t]['all'],mixed=masks[t]['all']&mixed[:n],uncovered=remaining,fresh=masks[t]['new_orders'])
            table[k]={s:count(v[:n],region,y!=base[t][:n]) for s,region in zones.items()}
            table[k]['test']=int(v[n:].sum())
        report[tag]=table
        print(tag,[(k,v['all'],v['uncovered'],v['test']) for k,v in table.items()],flush=True)
    report['method']='Fit robust pairwise log amount differences within the same positive receipt to registration, origin, deck and age. Weight each passenger equally, even with ten item pairs. Compare context-independent service levels, common context adjustments and outcome-specific adjustments. Evaluate the joint likelihood of orthogonal contrasts using a separate bank of bookings, a regularized covariance and heavy-tailed density. Growth and calibration rotate. These are spending adjustments; quantities and unit prices are unobserved.'
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
