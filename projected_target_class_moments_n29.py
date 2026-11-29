"""Calibrate test-batch passenger odds to class totals estimated from held-booking teacher residuals."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, data, tree
from paired_view_interactions_n28 import matrices
from tilted_learning_paths_n29 import split_test


def moment_design(frame):
    bills=frame[FEES]
    total=bills.sum(axis=1)
    paid=bills.gt(0).sum(axis=1).clip(upper=3).astype(str)
    group=frame.PassengerId.str[:4]
    sleep=frame.CryoSleep.astype('string').fillna('?')
    origin=frame.HomePlanet.fillna('?')
    deck=frame.Cabin.str[:1].fillna('?')
    features=pd.DataFrame(dict(paid=paid,origin=origin,deck=deck,side=frame.Cabin.str[-1].fillna('?'),
        size=group.map(group.value_counts()).clip(upper=4).astype(str),sleep=sleep,
        age=pd.cut(frame.Age,[-1,12,18,28,45,95]).astype('string').fillna('?'),
        total=pd.cut(total,[-1,0,300,850,1800,4000,np.inf]).astype(str),
        origin_paid=origin+'/'+paid,deck_sleep=deck+'/'+sleep))
    return np.c_[np.ones(len(frame)),pd.get_dummies(features,dtype=float).to_numpy()]


def projection(x,old,target):
    # The gradient is the difference between projected and desired outcome
    # moments. Quadratic shrinkage avoids enforcing noisy small-cohort totals.
    def objective(theta):
        logits=old+x@theta
        loss=np.logaddexp(0,logits).mean()-target@theta+.02*(theta@theta)
        gradient=x.T@expit(logits)/len(x)-target+.04*theta
        return loss,gradient
    fit=minimize(objective,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,options={'ftol':1e-11})
    assert fit.success,fit.message
    return old+x@fit.x


def estimate(x,features,y,g,train,query):
    inner_p=np.empty(len(train))
    for t,h in GroupKFold(3,shuffle=True,random_state=29105).split(train,groups=g[train]):
        inner_p[h]=tree().fit(x[train[t]],y[train[t]]).predict_proba(x[train[h]])[:,1]
    teacher=tree().fit(x[train],y[train]).predict_proba(x[query])[:,1]
    src=np.mean(features[train]*y[train,None],axis=0)
    residual=np.mean(features[train]*(y[train]-inner_p)[:,None],axis=0)
    return src,residual,teacher


def run():
    f,y,g,ids,folds,conf,base,masks,_=data()
    n=len(y)
    groups=f.PassengerId.str[:4].to_numpy()
    x=np.column_stack(matrices(f))
    raw=moment_design(f)
    cache,report={},{}
    for tag,fold in folds.items():
        current=base[tag]
        margin=conf*np.where(current,1.,-1.)
        tf=split_test(groups[n:],tag,g,fold)
        estimates=np.full((len(f),4),np.nan)
        for k in range(8):
            t=np.flatnonzero(fold!=k)
            hold=np.flatnonzero(fold==k)
            tq=n+np.flatnonzero(tf==k)
            q=np.r_[hold,tq]
            assert not np.isin(groups[q],g[t]).any()
            z=raw/raw[t].std(0).clip(.35)
            train_total,correction,teacher=estimate(x,z,y,g,t,q)
            for sample,mu in [(hold,teacher[:len(hold)]),(tq,teacher[len(hold):])]:
                model_total=np.mean(z[sample]*mu[:,None],axis=0)
                for j,goal in enumerate([train_total,model_total,model_total+correction]):
                    estimates[sample,j]=projection(z[sample],margin[sample],goal)
                estimates[sample,3]=mu
        assert np.isfinite(estimates).all()
        direct,expected,adjusted,teacher=estimates.T
        opp=(adjusted>=0)!=current
        rules=dict(source_totals=(direct>=0)!=current,adjusted=opp,
                   teacher_and_adjustment=opp & ((teacher>=.5)!=current),
                   both_targets=opp & ((direct>=0)!=current),
                   new_due_to_residual=opp & ((expected>=0)==current))
        result={}
        for key,flip in rules.items():
            result[key]={s:count(flip[:n],mask,current[:n]!=y) for s,mask in masks[tag].items()}
            result[key]['test']=int(flip[n:].sum())
        report[tag]=result
        cache[tag]=estimates
        print(tag,[(key,v['all'],v['hard']) for key,v in result.items()],flush=True)
    out=ART/'nov29_projected_target_class_moments'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/projected_target_class_moments.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
