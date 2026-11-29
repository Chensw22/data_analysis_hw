"""Integrate plausible missing registration values, comparing mode imputation and direct prediction."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from cabin_basket_champion_n29 import data

FIELDS=('HomePlanet','CryoSleep','Destination','VIP','AgeBand','CabinLocation')


def fields(frame):
    cabin=frame.Cabin.str.split('/',expand=True)
    group=frame.PassengerId.str[:4]
    age=frame.Age.to_numpy()
    cols=[frame[s] for s in FIELDS[:4]]+[pd.Series(np.where(np.isfinite(age),np.digitize(age,[13,18,25,40,60]),np.nan)),
          cabin[0]+cabin[2]]
    codes=[pd.factorize(s,sort=True)[0] for s in cols]
    blocks=[np.column_stack([a==i for i in range(a.max()+1)]) for a in codes]
    fees=frame[FEES].to_numpy()
    obs=np.log1p(np.nan_to_num(fees))
    x=np.c_[obs,~np.isfinite(fees),np.log1p(np.nansum(fees,axis=1)),
            group.map(group.value_counts()),pd.to_numeric(group),pd.to_numeric(frame.PassengerId.str[5:])]
    return x,codes,blocks


def fit(x,codes,blocks,y,t,q):
    full=np.column_stack([x,*blocks])
    current=tree().fit(full[t],y[t]).predict_proba(full[q])[:,1]
    result=np.tile(current[:,None,None],(1,len(codes),4))
    for j,states in enumerate(codes):
        use=np.flatnonzero(states[q]<0)
        if not len(use):
            continue
        query=q[use]
        obs=t[states[t]>=0]
        context=np.column_stack([x,*[v for k,v in enumerate(blocks) if k!=j]])
        category=tree().fit(context[obs],states[obs])
        mass=category.predict_proba(context[query])
        present=category.classes_
        seen=tree().fit(np.c_[context[obs],blocks[j][obs]],y[obs])
        unobserved=tree().fit(context[obs],y[obs]).predict_proba(context[query])[:,1]
        candidates=[]
        for state in present:
            choice=np.zeros((len(query),blocks[j].shape[1]))
            choice[:,state]=1.
            candidates.append(seen.predict_proba(np.c_[context[query],choice])[:,1])
        values=np.column_stack(candidates)
        most=values[np.arange(len(query)),mass.argmax(1)]
        marginal=(mass*values).sum(1)
        result[use,j,:]=np.column_stack([current[use],unobserved,most,marginal])
    return logit(result.clip(.001,.999))


def policies(raw,missing,b,conf):
    sign=np.where(b,-1.,1.)[:,None,None]
    signed=raw*sign
    denom=missing.sum(1).clip(1)
    native,drop,mode,marginal=((signed*missing[:,:,None]).sum(1)/denom[:,None]).T
    eligible=missing.any(1)
    return dict(any_marginal=eligible&(marginal>0),new_over_native=eligible&(marginal>0)&(native<=0),
                new_over_omission=eligible&(marginal>0)&(drop<=0),
                new_over_mode=eligible&(marginal>0)&(mode<=0),
                distinct_from_three=eligible&(marginal>0)&(np.maximum.reduce([native,drop,mode])<=0),
                integrated_gain=eligible&(marginal>0)&(marginal-mode>conf))


def run():
    f,y,g,ids,folds,conf,base,masks,solo=data()
    x,codes,blocks=fields(f)
    missing=np.column_stack(codes)<0
    n=len(y)
    report,cache={},{}
    for tag,fold in folds.items():
        raw=np.zeros((len(f),len(codes),4))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero((fold==k)&missing[:n].any(1)) if k<8 else n+np.flatnonzero(missing[n:].any(1))
            assert not np.isin(g[t],f.PassengerId.iloc[q].str[:4]).any()
            if k==8 and tag=='ordered':
                raw[q]=cache['random'][q]
            else:
                raw[q]=fit(x,codes,blocks,y,t,q)
        cache[tag]=raw
        b=base[tag]
        rows={}
        for name,flag in policies(raw,missing,b,conf).items():
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in masks[tag].items()}
            row['by_missing_field']={s:count(flag[:n]&missing[:n,j],masks[tag]['all'],b[:n]!=y) for j,s in enumerate(FIELDS)}
            row['test']=int(flag[n:].sum())
            rows[name]=row
        report[tag]=rows
        print(tag,[(s,v['all'],v['hard'],v['test']) for s,v in rows.items()],flush=True)
    dst=ART/'nov29_marginalize_missing_registration'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/'aligned.npz',ids=ids,y=y,missing=missing,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/marginalize_missing_registration.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
