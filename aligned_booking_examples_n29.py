"""Transport honest individual prediction residuals between similar, equally sized complete bookings."""
import json

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit, logit, softmax
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count, data, tree
from paired_view_interactions_n28 import matrices


def align(cost):
    # A fixed-cost bipartite assignment makes every reference member available
    # once. A separate row-normalized control allows reusing the same member.
    kernel=np.exp(-(cost-cost.min(axis=2,keepdims=True)).clip(0,18)/.40)
    independent=kernel/kernel.sum(2,keepdims=True)
    weights=independent.copy()
    for _ in range(100):
        weights/=weights.sum(1,keepdims=True)
        weights/=weights.sum(2,keepdims=True)
        if np.max(abs(weights.sum(1)-1))<.005:
            break
    return independent,weights


def residuals(x,groups,y,t,q):
    estimate=np.zeros(len(y))
    for a,b in GroupKFold(3,shuffle=True,random_state=29189).split(t,groups=groups[t]):
        cfg=tree().fit(x[t[a]],y[t[a]])
        estimate[t[b]]=cfg.predict_proba(x[t[b]])[:,1]
    direct=tree().fit(x[t],y[t]).predict_proba(x[q])[:,1]
    return y.astype(float)-estimate,direct


def fit(views,groups,rosters,y,t,q):
    x=np.column_stack(views)
    res,direct=residuals(x,groups,y,t,q)
    scores=np.repeat(direct[:,None],3,axis=1)
    row_index=np.full(len(groups),-1,int)
    row_index[q]=np.arange(len(q))
    x=np.column_stack([v/(v[t].std(0).clip(.3)*np.sqrt(v.shape[1])) for v in views[:3]])
    for size,orders in rosters.items():
        if size==1:
            continue
        train=orders[np.isin(orders[:,0],t)]
        query=orders[np.isin(orders[:,0],q)]
        if not len(train) or not len(query):
            continue
        assert np.isin(train,t).all() and np.isin(query,q).all()
        centers=x[train].mean(axis=1)
        distances=cdist(x[query].mean(axis=1),centers)
        for members,row in zip(query,distances):
            refs=train[np.argsort(row,kind='stable')[:64]]
            cost=cdist(x[members],x[refs.ravel()]).reshape(size,len(refs),size).transpose(1,0,2)
            independent,balanced=align(cost)
            for j,w in enumerate([independent,balanced],start=1):
                group_cost=(w*cost).sum(2).mean(1)
                priority=softmax(-group_cost/.35)
                # Both controls see the same source orders and the same held-out residuals.
                shift=np.einsum('a,aij,aj->i',priority,w,res[refs])
                dest=row_index[members]
                scores[dest,j]=np.clip(direct[dest]+shift,.005,.995)
    return logit(scores.clip(.005,.995))


def run():
    f,y,g,ids,folds,conf,base,masks,solo=data()
    n=len(y)
    groups=f.PassengerId.str[:4].to_numpy()
    members={}
    for ix in f.groupby(f.PassengerId.str[:4]).indices.values():
        members.setdefault(len(ix),[]).append(ix)
    rosters={k:np.stack(rows) for k,rows in members.items()}
    views=matrices(f)
    report,cache={},{}
    for mode,fold in folds.items():
        raw=np.empty((len(f),3))
        for k in range(9):
            train=np.flatnonzero(fold!=k)
            query=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(f))
            assert not np.isin(groups[train],groups[query]).any()
            if mode=='ordered' and k==8:
                raw[query]=cache['random'][query]
            else:
                raw[query]=fit(views,groups,rosters,y,train,query)
        direct,free,balanced=raw.T
        b=base[mode]
        signed=conf*np.where(b,1.,-1.)
        dissent=~solo & ((balanced>=0)!=b)
        transported=dissent & ((signed+balanced-direct>=0)!=b)
        rules=dict(relative_to_individual=transported,assignment_only=transported & ((signed+balanced-free>=0)!=b),
                   both_matching_methods=transported & ((free>=0)!=b))
        row={}
        for key,rule in rules.items():
            row[key]={s:count(rule[:n],mask,b[:n]!=y) for s,mask in masks[mode].items()}
            row[key]['test']=int(rule[n:].sum())
        row['native_multiplayer_accuracy']=((raw[:n][~solo[:n]]>=0)==y[~solo[:n],None]).mean(0).tolist()
        report[mode]=row
        cache[mode]=raw
        print(mode,row['relative_to_individual'],row['assignment_only'],flush=True)
    out=ART/'nov29_aligned_booking_examples'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/aligned_booking_examples.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
