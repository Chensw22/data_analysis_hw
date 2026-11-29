"""Compare joint and independent cabin placement and spending evidence for the same passengers."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from coupled_service_champion_n29 import data
from coupled_service_families_n29 import design
from registry_charge_state_dependence_n29 import predict


def contexts(frame):
    cabin=frame.Cabin.str.split('/',expand=True)
    group=frame.PassengerId.str[:4]
    nums=pd.to_numeric(cabin[1])
    rows=frame[['HomePlanet','CryoSleep','Destination','VIP']].astype('string').fillna('?')
    registration=pd.get_dummies(rows,dtype=float)
    # Raw berth numbers are deck-specific. For a hidden deck use only a
    # ship-wide booking coordinate, shared by the joint and independent estimates.
    common=np.c_[registration,frame.Age.fillna(-1),group.map(group.value_counts()),
                 pd.to_numeric(group),frame[FEES].isna()]
    deck=cabin[0].fillna('?')
    side=cabin[2].fillna('?')
    configs=[(np.c_[common,pd.get_dummies(side,dtype=float)],deck),
             (np.c_[common,pd.get_dummies(deck,dtype=float),nums.fillna(-1)],side)]
    return [(x,pd.factorize(c,sort=True)[0]) for x,c in configs],design(frame)[1]


def policies(raw,b,conf,cell):
    sign=np.where(b,-1.,1.)[:,None]
    joint=raw[:,:,0]*sign
    diff=raw[:,:,1]*sign
    change=(joint>0)&(diff>conf[:,None])
    return dict(deck=change[:,0],side=change[:,1],both=change.all(1),
                average=(joint.mean(1)>0)&(diff.mean(1)>conf),
                deck_paying=change[:,0]&(cell!=0),deck_no_positive=change[:,0]&(cell==0))


def run():
    f,y,g,ids,folds,conf,parent,masks,solo=data()
    n=len(y)
    inputs,cell=contexts(f)
    with np.load(ART/'nov29_nested_solo_error_pairs/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        core=z['shared_solo']
    cache,report={},{}
    for tag,fold in folds.items():
        raw=np.empty((len(f),2,2))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(f))
            assert not np.isin(g[t],f.PassengerId.iloc[q].str[:4]).any()
            if k==8 and tag=='ordered':
                raw[q]=cache['random'][q]
            else:
                for j,(x,a) in enumerate(inputs):
                    raw[q,j]=predict(x,a,cell,y,t,q)
        cache[tag]=raw
        b=parent[tag]
        rows={}
        for name,flag in policies(raw,b,conf,cell).items():
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in dict(masks[tag],recurring_solo=core).items()}
            row['test']=int(flag[n:].sum())
            rows[name]=row
        report[tag]=rows
        print(tag,[(s,v['all'],v['recurring_solo'],v['test']) for s,v in rows.items()],flush=True)
    dst=ART/'nov29_cabin_basket_dependence'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/cabin_basket_dependence.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
