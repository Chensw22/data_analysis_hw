"""Predict cabin assignment under both outcomes, progressively revealing actual receipt details."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from cabin_basket_champion_n29 import data
from cabin_basket_dependence_n29 import contexts


def feature_views(frame):
    configs,cell=contexts(frame)
    fees=frame[FEES].to_numpy()
    level=np.c_[cell%2,cell//2]
    amounts=np.log1p(np.nan_to_num(fees))
    # Keep masked views explicitly marked, so hiding a bill cannot turn it into an observed zero.
    return [(a,[np.c_[x,level*coarse,amounts*full,np.full(len(x),coarse),np.full(len(x),full)]
                for coarse,full in [(0,0),(1,0),(1,1)]]) for x,a in configs]


def score(target,views,y,t,q):
    start=tree().fit(views[-1][t],y[t]).predict(views[-1][q],raw_score=True)
    bank=np.vstack([np.c_[v[t],y[t]] for v in views])
    model=tree().fit(bank,np.tile(target[t],3))
    class_ids=model.classes_
    correction=[]
    for v in views:
        odds=[]
        for cls in (False,True):
            pred=model.predict_proba(np.c_[v[q],np.full(len(q),cls)])
            p=np.full((len(q),target.max()+1),1.e-6)
            p[:,class_ids]+=pred
            odds.append(np.log(p[np.arange(len(q)),target[q]]))
        correction.append(odds[1]-odds[0])
    return np.column_stack([start,*correction])


def policies(raw,b,conf):
    signed=raw*np.where(b,-1.,1.)[:,None,None]
    prior,none,coarse,full=(signed[:,:,j] for j in range(4))
    exact=(prior+full>0)&(full-coarse>conf[:,None])
    total=(prior+full>0)&(full-none>conf[:,None])
    return dict(deck=exact[:,0],side=exact[:,1],both_amount=exact.all(1),
                either_amount=exact.any(1),both_total=total.all(1),
                either_total=total.any(1),two_scales=(total&exact).all(1))


def run():
    f,y,g,ids,folds,conf,ref,masks,solo=data()
    n=len(y)
    configs=feature_views(f)
    report,cache={},{}
    with np.load(ART/'nov29_nested_solo_error_pairs/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        core=z['shared_solo']
    for tag,fold in folds.items():
        raw=np.empty((len(f),2,4))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(f))
            assert not np.isin(g[t],f.PassengerId.iloc[q].str[:4]).any()
            if k==8 and tag=='ordered':
                raw[q]=cache['random'][q]
            else:
                for j,(a,views) in enumerate(configs):
                    raw[q,j]=score(a,views,y,t,q)
        cache[tag]=raw
        b=ref[tag]
        rows={}
        for name,flag in policies(raw,b,conf).items():
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in dict(masks[tag],prior_recurring_solo=core).items()}
            row['test']=int(flag[n:].sum())
            rows[name]=row
        report[tag]=rows
        print(tag,[(s,v['all'],v['hard'],v['test']) for s,v in rows.items()],flush=True)
    dst=ART/'nov29_reverse_cabin_basket_evidence'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/reverse_cabin_basket_evidence.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
