"""Optimize the ranking of exceptions against the highest-scoring ordinary passengers."""
import json

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from matched_receipt_risk_sets_n29 import design
from remaining_shared_misses_after_panels_n29 import repeated_objections
from tied_cabin_age_releases_n29 import data


def rank(x, y, t, q, tail_fraction):
    # Optimize pairwise loss against the upper tail of currently highest-risk controls.
    # Each iteration has the same number of opponents per positive in both experiments.
    pos, neg = np.flatnonzero(y[t]), np.flatnonzero(~y[t])
    z = np.zeros(len(t))
    query = np.zeros(len(q))
    rng = np.random.default_rng(30251)
    for k in range(90):
        # Randomized tie-breaking gives each control a chance at initialization.
        order = rng.permutation(neg)
        order = order[np.argsort(-z[order],kind='stable')]
        bank = order[:int(np.ceil(len(order)*tail_fraction))]
        left = np.repeat(pos,12)
        right = rng.choice(bank,len(left))
        loss = expit(z[right]-z[left])
        idx = np.r_[left,right]
        grad=np.bincount(idx,weights=np.r_[loss,-loss],minlength=len(t))
        curve=loss*(1-loss)
        hess=np.bincount(idx,weights=np.r_[curve,curve],minlength=len(t))
        use=hess>0
        model=DecisionTreeRegressor(max_leaf_nodes=8,min_samples_leaf=16,random_state=k)
        model.fit(x[t[use]],grad[use]/(hess[use]+.5),sample_weight=hess[use]+.5)
        z+=.075*model.predict(x[t])
        query+=.075*model.predict(x[q])
    return query


def calibrate(score,y,cal_size):
    train=score[:cal_size]
    sd=train.std().clip(.01)
    x=((score-train.mean())/sd)[:,None]
    # Allow the high-risk end a different slope, estimated only on the calibration orders.
    knot=np.quantile(x[:cal_size],[.65,.9],axis=0).ravel()
    basis=np.c_[x,np.maximum(x-knot,0)]
    model=LogisticRegression(C=.45,solver='newton-cholesky').fit(basis[:cal_size],y)
    return model.decision_function(basis[cal_size:])


def fit(x,event,g,dom,t,q):
    result=np.zeros((len(q),2,2))
    for domain in (0,2):
        tr=t[dom[t]==domain]
        seek=np.flatnonzero(dom[q]==domain)
        for j,(aa,cc) in enumerate(GroupKFold(2,shuffle=True,random_state=30523).split(tr,groups=g[tr])):
            a,c=tr[aa],tr[cc]
            assert not np.isin(g[a],g[np.r_[c,q]]).any() and not np.isin(g[c],g[q]).any()
            for h,fraction in enumerate((1.,.20)):
                scores=rank(x,event,a,np.r_[c,q[seek]],fraction)
                result[seek,j,h]=calibrate(scores,event[c],len(c))
    return result


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same=data()
    n=len(y)
    x,svc,dom,*_=design(f)
    groups=f.PassengerId.str[:4].to_numpy()
    eligible=dom!=1
    event=y^(dom[:n]==0)
    core,rep=repeated_objections(f,y,ids,folds,conf,base,masks,solo,same)
    quiet=core&~rep.any(1)
    out=ART/'nov29_high_specificity_spending_ranking'
    out.mkdir(exist_ok=True)
    report=dict(method='In each spending domain optimize pairwise logistic loss against the highest-scoring 20% of ordinary outcomes, versus all ordinary outcomes with identical tree capacity and pair budget. Calibrate odds independently in both directions of a two-way order partition. Neither development nor calibration uses the outer held orders.',splits={})
    for tag, fold in folds.items():
        raw=np.zeros((len(ids),2,2))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero((fold==k)&eligible[:n]) if k<8 else n+np.flatnonzero(eligible[n:])
            path=out/(f'{tag}_{k}.npz' if k<8 else 'test.npz')
            if not path.exists():
                scores=fit(x,event,groups,dom,t,q)
                np.savez_compressed(path,ids=ids[q],t=t,labels=y[t],scores=scores)
            with np.load(path) as z:
                for key,val in [('ids',ids[q]),('t',t),('labels',y[t])]:
                    np.testing.assert_array_equal(z[key],val)
                raw[q]=z['scores']
        b=base[tag]
        signed=raw*np.where(b^(dom==0),-1.,1.)[:,None,None]
        full,tail=signed.mean(1).T
        votes=(signed[:,:,1]>0).all(1)
        rules=dict(full=full>0,tail=tail>0,increment=(tail>0)&(full<=0),
                   stable_increment=votes&(full<=0),agree=votes&(full>0),
                   strong_increment=votes&(tail-full>conf))
        rows={}
        for name,change in rules.items():
            rows[name]={}
            for code,pop in [('zero',dom==0),('personal',dom==2),('both',eligible)]:
                flag=change&pop&same[tag]
                row={s:count(flag[:n],m,b[:n]!=y) for s,m in dict(masks[tag],persistent=quiet).items()}
                row['test']=int(flag[n:].sum())
                rows[name][code]=row
        report['splits'][tag]=rows
        print(tag,[(k,v['both']['all'],v['both']['persistent'],v['both']['test']) for k,v in rows.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/high_specificity_spending_ranking.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
