"""Share sparse cabin/basket counts through deck, side and individual service interaction terms."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from cabin_basket_champion_n29 import data
from calibrated_cabin_receipt_tables_n29 import balanced_tables
from coherent_berth_receipt_distribution_n29 import density, features


def coding(frame):
    cab=frame.Cabin.str.split('/',expand=True)
    _,names=pd.factorize((cab[0]+cab[2]).fillna('?'),sort=True)
    deck=np.array([s[0] for s in names])
    side=np.array([s[-1] for s in names])
    location=np.c_[deck[:,None]==np.unique(deck), side[:,None]==np.unique(side)].astype(float)
    bits=((np.arange(32)[:,None] & (2**np.arange(5)))!=0).astype(float)
    pair=np.column_stack([bits[:,i]*bits[:,j] for i,j in combinations(range(5),2)])
    return location,[bits,np.c_[bits,pair]]


def association(obs,expected,location,bills):
    # Cell intercepts for each margin absorb calibration errors in the two base forecasts.
    # The row/column terms cancel when the fitted table is normalized to query margins.
    l,r=location.shape
    m,c=bills.shape
    k=l+m+r*c
    features=np.concatenate([np.broadcast_to(np.eye(l)[:,None,:],(l,m,l)),
                             np.broadcast_to(np.eye(m)[None,:,:],(l,m,m)),
                             (location[:,None,:,None]*bills[None,:,None,:]).reshape(l,m,r*c)],axis=2).reshape(-1,k)
    obs,expected=obs.reshape(2,-1),expected.reshape(2,-1)
    signs=np.array([-1.,1.])[:,None]
    ridge=np.r_[np.full(l+m,2.),np.full(r*c,12.)]
    def objective(flat):
        common,difference=flat.reshape(2,k)
        eta=common@features.T+signs*(difference@features.T)
        mu=expected*np.exp(eta)
        objective=(mu-obs*eta).sum()+.5*(ridge*(common**2+2*difference**2)).sum()
        deriv=(mu-obs)@features
        return objective,np.r_[deriv.sum(0)+ridge*common,(signs*deriv).sum(0)+2*ridge*difference]
    fitting=minimize(objective,np.zeros(2*k),jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-10})
    if not fitting.success:
        raise RuntimeError(fitting.message)
    common,delta=fitting.x.reshape(2,k)
    eta=common@features.T+signs*(delta@features.T)
    shared=np.exp(common@features.T).reshape(l,m)
    return np.exp(eta).reshape(2,l,m),shared


def fit_bank(x,loc,bill,encoding,y,t,cal,q):
    l,bs=encoding
    width=len(l)
    idx=np.r_[cal,q]
    train=np.c_[x[t],y[t]]
    prior=tree().fit(x[t],y[t]).predict(x[q],raw_score=True)
    cabin=tree().fit(train,loc[t])
    receipt=tree().fit(train,bill[t])
    forecasts,obs,expected=[],[],[]
    for cls in (False,True):
        ask=np.c_[x[idx],np.full(len(idx),cls)]
        a,b=density(cabin,ask,width),density(receipt,ask,32)
        ok=y[cal]==cls
        obs.append(np.bincount(32*loc[cal[ok]]+bill[cal[ok]],minlength=width*32).reshape(width,32))
        expected.append(a[:len(cal)][ok].T@b[:len(cal)][ok])
        forecasts.append((a[len(cal):],b[len(cal):]))
    actual=[]
    for basis in bs:
        ratios,shared=association(np.array(obs),np.array(expected),l,basis)
        per_class=[]
        for cls,(a,b) in enumerate(forecasts):
            stats=[]
            for ratio in [shared,ratios[cls]]:
                chunks=[]
                for i in range(0,len(q),192):
                    qr=q[i:i+192]
                    table=balanced_tables(a[i:i+len(qr)],b[i:i+len(qr)],ratio)
                    chunks.extend(table[np.arange(len(qr)),loc[qr],bill[qr]])
                stats.append(np.log(np.array(chunks).clip(1e-15)))
            per_class.append(np.column_stack(stats))
        ll=per_class[1]-per_class[0]
        actual.append(np.c_[prior+ll[:,1],ll[:,1]-ll[:,0]])
    return np.stack(actual,axis=1)


def policies(raw,b,conf):
    sign=np.where(b,-1.,1.)[:,None,None]
    pred=raw[:,:,:,0]*sign
    gain=raw[:,:,:,1]*sign
    sel=(pred.mean(1)>0)&(gain.mean(1)>conf[:,None])
    return dict(main=sel[:,0],paired=sel[:,1],both=sel.all(1),
                agreement=((pred>0)&(gain>conf[:,None,None])).all((1,2)),
                pooled=(pred.mean((1,2))>0)&(gain.mean((1,2))>conf))


def run():
    f,y,g,ids,folds,conf,base,masks,_=data()
    x,loc,_,_=features(f)
    bill=f[FEES].gt(0).to_numpy().astype(int)@(2**np.arange(5))
    encoding=coding(f)
    n=len(y)
    report,cache={},{}
    for tag,fold in folds.items():
        raw=np.empty((len(f),2,2,2))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(f))
            assert not np.isin(g[t],f.PassengerId.iloc[q].str[:4]).any()
            if tag=='ordered' and k==8:
                raw[q]=cache['random'][q]
                continue
            for j,(a,b) in enumerate(GroupKFold(2,shuffle=True,random_state=29172).split(t,groups=g[t])):
                raw[q,j]=fit_bank(x,loc,bill,encoding,y,t[a],t[b],q)
        cache[tag]=raw
        b=base[tag]
        rows={}
        for name,flag in policies(raw,b,conf).items():
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in masks[tag].items()}
            row['test']=int(flag[n:].sum())
            rows[name]=row
        report[tag]=rows
        print(tag,[(s,v['all'],v['hard'],v['test']) for s,v in rows.items()],flush=True)
    dst=ART/'nov29_pooled_cabin_service_associations'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/pooled_cabin_service_associations.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
