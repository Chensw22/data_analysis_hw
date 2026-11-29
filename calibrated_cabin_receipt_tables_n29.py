"""Calibrate full five-service and cabin contingency tables on bookings disjoint from margin fitting."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from cabin_basket_champion_n29 import data
from coherent_berth_receipt_distribution_n29 import features,density


def balanced_tables(a,b,ratio):
    # Iterative proportional fitting transfers excess cell frequencies while
    # preserving the two conditional marginal forecasts for this passenger.
    v=np.broadcast_to(ratio,(len(a),*ratio.shape)).copy()
    for _ in range(40):
        v*=(a/v.sum(2))[:,:,None]
        v*=(b/v.sum(1))[:,None,:]
    np.testing.assert_allclose(v.sum(2),a,rtol=2e-4,atol=1.e-7)
    np.testing.assert_allclose(v.sum(1),b,rtol=2e-4,atol=1.e-7)
    return v


def score_bank(x,loc,bills,y,support,est,q):
    width=int(loc.max())+1
    qa=np.r_[est,q]
    xc=np.c_[x[support],y[support]]
    cabin_model=tree().fit(xc,loc[support])
    prior=tree().fit(x[support],y[support]).predict(x[q],raw_score=True)
    result=[]
    for state in bills:
        nstate=int(state.max())+1
        bill_model=tree().fit(xc,state[support])
        masses=[]
        for cls in (False,True):
            xq=np.c_[x[qa],np.full(len(qa),cls)]
            a=density(cabin_model,xq,width)
            b=density(bill_model,xq,nstate)
            chosen=y[est]==cls
            obs=np.bincount(loc[est[chosen]]*nstate+state[est[chosen]],minlength=width*nstate).reshape(width,nstate)
            pred=a[:len(est)][chosen].T@b[:len(est)][chosen]
            # Sparse cells stay close to independent unless replicated in calibration orders.
            ratio=((obs+3.)/(pred+3.)).clip(.12,8.)
            at,bt=a[len(est):],b[len(est):]
            independent=at[np.arange(len(q)),loc[q]]*bt[np.arange(len(q)),state[q]]
            actual=[]
            for j in range(0,len(q),150):
                rows=q[j:j+150]
                table=balanced_tables(at[j:j+len(rows)],bt[j:j+len(rows)],ratio)
                actual.extend(table[np.arange(len(rows)),loc[rows],state[rows]])
            masses.append(np.log(np.c_[actual,independent].clip(1e-15)))
        ll=masses[1]-masses[0]
        result.append(np.c_[prior+ll[:,0],ll[:,0]-ll[:,1]])
    return np.stack(result,axis=1)


def predict(x,loc,bills,y,g,t,q):
    values=[]
    for left,right in GroupKFold(2,shuffle=True,random_state=29172).split(t,groups=g[t]):
        support,est=t[left],t[right]
        assert not np.isin(g[support],g[est]).any()
        values.append(score_bank(x,loc,bills,y,support,est,q))
    return np.stack(values,axis=1)


def policies(raw,b,conf):
    sign=np.where(b,-1.,1.)[:,None,None]
    pred=raw[:,:,:,0]*sign
    delta=raw[:,:,:,1]*sign
    model=(pred.mean(1)>0)&(delta.mean(1)>conf[:,None])
    repeated=((pred>0)&(delta>conf[:,None,None])).all(1)
    return dict(coarse=model[:,0],five_services=model[:,1],both=model.all(1),
                replicated_five=repeated[:,1],replicated_both=repeated.all(1),
                additional_five=model[:,1]&~model[:,0])


def run():
    f,y,g,ids,folds,conf,base,masks,solo=data()
    x,loc,coarse,_=features(f)
    exact=f[FEES].gt(0).to_numpy().astype(int)@(2**np.arange(5))
    n=len(y)
    cache,report={},{}
    for tag,fold in folds.items():
        raw=np.empty((len(f),2,2,2))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(f))
            assert not np.isin(g[t],f.PassengerId.iloc[q].str[:4]).any()
            if tag=='ordered' and k==8:
                raw[q]=cache['random'][q]
            else:
                raw[q]=predict(x,loc,[coarse,exact],y,g,t,q)
        cache[tag]=raw
        b=base[tag]
        rows={}
        for name,flag in policies(raw,b,conf).items():
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in masks[tag].items()}
            row['test']=int(flag[n:].sum())
            rows[name]=row
        report[tag]=rows
        print(tag,[(s,v['all'],v['hard'],v['test']) for s,v in rows.items()],flush=True)
    dst=ART/'nov29_calibrated_cabin_receipt_tables'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/calibrated_cabin_receipt_tables.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
