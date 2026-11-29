"""Compare receipt likelihood at the actual cabin to forecasts that hide deck and side singly or jointly."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, FEES, count, tree
from coupled_service_champion_n29 import data
from coupled_service_families_n29 import design


def features(frame):
    group=frame.PassengerId.str[:4]
    cabin=frame.Cabin.str.split('/',expand=True)
    reg=pd.get_dummies(frame[['HomePlanet','CryoSleep','Destination','VIP']].astype('string').fillna('?'),dtype=float)
    x=np.c_[reg,frame.Age.fillna(-1),group.map(group.value_counts()),pd.to_numeric(group),frame[FEES].isna()]
    deck=pd.get_dummies(cabin[0].fillna('?'),dtype=float).to_numpy()
    side=pd.get_dummies(cabin[2].fillna('?'),dtype=float).to_numpy()
    return [np.c_[x,deck*d,side*s] for d,s in [(0,0),(1,0),(0,1),(1,1)]],design(frame)[1]


def estimate(views,bill,y,t,q):
    prior=tree().fit(views[-1][t],y[t]).predict(views[-1][q],raw_score=True)
    bank=np.vstack([np.c_[x[t],y[t]] for x in views])
    model=tree().fit(bank,np.tile(bill[t],len(views)))
    np.testing.assert_array_equal(model.classes_,np.arange(4))
    update=[]
    for x in views:
        pos=[]
        for label in (False,True):
            m=model.predict_proba(np.c_[x[q],np.full(len(q),label)])
            pos.append(np.log(m[np.arange(len(q)),bill[q]].clip(1e-8)))
        update.append(pos[1]-pos[0])
    return np.column_stack([prior,*update])


def policies(raw,b,conf):
    s=raw*np.where(b,-1.,1.)[:,None]
    prior,absent,deck,side,both=s.T
    direct=prior+both>0
    excess=both-deck-side+absent
    return dict(direct=direct,location_increment=direct&(both-absent>conf),
                both_separate=direct&(both-deck>conf)&(both-side>conf),
                joint_increment=direct&(excess>conf),
                new_crossing=direct&(prior+deck<=0)&(prior+side<=0))


def run():
    f,y,g,ids,folds,conf,base,masks,solo=data()
    n=len(y)
    views,bill=features(f)
    with np.load(ART/'nov29_nested_solo_error_pairs/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        cohort=z['shared_solo']
    cache,report={},{}
    for tag,fold in folds.items():
        raw=np.empty((len(f),5))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(f))
            assert not np.isin(g[t],f.PassengerId.iloc[q].str[:4]).any()
            if k==8 and tag=='ordered':
                raw[q]=cache['random'][q]
            else:
                raw[q]=estimate(views,bill,y,t,q)
        cache[tag]=raw
        b=base[tag]
        rows={}
        for name,flag in policies(raw,b,conf).items():
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in dict(masks[tag],recurring_solo=cohort).items()}
            row['test']=int(flag[n:].sum())
            rows[name]=row
        report[tag]=rows
        print(tag,[(s,v['all'],v['recurring_solo'],v['test']) for s,v in rows.items()],flush=True)
    dst=ART/'nov29_masked_cabin_receipt_likelihood'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/masked_cabin_receipt_likelihood.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
