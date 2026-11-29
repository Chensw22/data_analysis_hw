"""Estimate joint spending associations after residualizing passenger profiles on independent bookings."""
import json

import numpy as np
from scipy.special import logit
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from cabin_basket_champion_n29 import data
from coupled_service_families_n29 import design
from paired_view_interactions_n28 import matrices


def features(frame):
    reg,_,berth,party=matrices(frame)
    _,cell=design(frame)
    coding=np.c_[np.arange(4)%2,np.arange(4)//2,np.arange(4)==3]
    return np.c_[reg,berth,party,frame[FEES].isna()],cell,coding.astype(float)


def slopes(values,residual,prior,penalty):
    gram=values.T@values+penalty*np.eye(values.shape[1])
    return np.linalg.solve(gram,values.T@residual+penalty*prior)


def fit(x,cell,coding,y,g,t,q):
    runs=[]
    for fit_indices,est_indices in GroupKFold(3,shuffle=True,random_state=29382).split(t,groups=g[t]):
        support,est=t[fit_indices],t[est_indices]
        assert not np.isin(g[support],g[est]).any()
        targets=np.r_[est,q]
        p=tree().fit(x[support],y[support]).predict_proba(x[targets])[:,1]
        router=tree().fit(x[support],cell[support])
        np.testing.assert_array_equal(router.classes_,np.arange(4))
        mass=router.predict_proba(x[targets])
        z=coding[cell[targets]]-mass@coding
        residual=y[est]-p[:len(est)]
        forest=ExtraTreesRegressor(n_estimators=28,min_samples_leaf=150,max_features=.8,n_jobs=2,random_state=29410)
        forest.fit(x[support],np.c_[y[support],coding[cell[support]]])
        leaves=forest.apply(x[targets])
        score=[]
        for width in (2,3):
            local=z[:len(est),:width]
            base=slopes(local,residual,np.zeros(width),3.)
            delta=np.zeros(len(q))
            for k in range(leaves.shape[1]):
                a,b=leaves[:len(est),k],leaves[len(est):,k]
                for leaf in np.unique(b):
                    m=a==leaf
                    qs=np.flatnonzero(b==leaf)
                    beta=slopes(local[m],residual[m],base,5.)
                    delta[qs]+=z[len(est)+qs,:width]@beta/leaves.shape[1]
            score.append(logit((p[len(est):]+delta).clip(.005,.995)))
        runs.append(np.column_stack(score))
    return np.stack(runs,axis=1)


def policies(raw,b,conf):
    z=raw*np.where(b,-1.,1.)[:,None,None]
    additive,joint=z[:,:,0],z[:,:,1]
    return dict(joint_agrees=(joint>0).all(1),added_by_joint=(joint>0).all(1)&(additive.mean(1)<=0),
                interaction_gain=(joint.mean(1)>0)&((joint-additive).mean(1)>conf),
                replicated_gain=((joint>0)&(joint-additive>conf[:,None])).all(1))


def run():
    f,y,g,ids,folds,conf,base,masks,_=data()
    n=len(y)
    x,cell,coding=features(f)
    report,cache={},{}
    for tag,fold in folds.items():
        raw=np.empty((len(f),3,2))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(f))
            assert not np.isin(g[t],f.PassengerId.iloc[q].str[:4]).any()
            if tag=='ordered' and k==8:
                raw[q]=cache['random'][q]
            else:
                raw[q]=fit(x,cell,coding,y,g,t,q)
        cache[tag]=raw
        b=base[tag]
        rows={}
        for name,flag in policies(raw,b,conf).items():
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in masks[tag].items()}
            row['test']=int(flag[n:].sum())
            rows[name]=row
        report[tag]=rows
        print(tag,[(name,r['all'],r['hard'],r['test']) for name,r in rows.items()],flush=True)
    dst=ART/'nov29_local_residual_basket_effects'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/local_residual_basket_effects.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
