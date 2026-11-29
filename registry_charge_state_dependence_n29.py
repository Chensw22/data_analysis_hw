"""Measure co-occurrence of registration fields and spending patterns using matched marginals."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, FEES, count, tree
from coupled_service_champion_n29 import data
from coupled_service_families_n29 import design

FIELDS=('HomePlanet','Destination','CryoSleep')


def contexts(frame,field):
    cabin=frame.Cabin.str.split('/',expand=True)
    other=frame[[col for col in (*FIELDS,'VIP') if col!=field]].copy()
    other['Deck']=cabin[0]
    other['Side']=cabin[2]
    categories=pd.get_dummies(other.astype('string').fillna('?'),dtype=float)
    group=frame.PassengerId.str[:4]
    x=np.c_[categories,frame.Age.fillna(-1),pd.to_numeric(cabin[1]).fillna(-1),
            group.map(group.value_counts()),frame[FEES].isna()]
    states=pd.factorize(frame[field].astype('string').fillna('?'),sort=True)[0]
    return x,states


def predict(x,a,b,y,t,q):
    k=a.max()+1
    prior=tree().fit(x[t],y[t]).predict(x[q],raw_score=True)
    clf=tree().fit(np.c_[x[t],y[t]],4*a[t]+b[t])
    ll=[]
    for label in [False,True]:
        mass=np.full((len(q),4*k),1.e-5)
        mass[:,clf.classes_]+=clf.predict_proba(np.c_[x[q],np.full(len(q),label)])
        mass=mass.reshape(len(q),k,4)/(1+4*k*1.e-5)
        i=np.arange(len(q))
        joint=mass[i,a[q],b[q]]
        independent=mass.sum(2)[i,a[q]]*mass.sum(1)[i,b[q]]
        ll.append(np.log(np.c_[joint,independent]))
    ratios=ll[1]-ll[0]
    return np.c_[prior+ratios[:,0],ratios[:,0]-ratios[:,1]]


def policies(raw,parent,conf):
    orient=np.where(parent,-1.,1.)[:,None]
    logits=raw[:,:,0]*orient
    extra=raw[:,:,1]*orient
    individual=(logits>0)&(extra>conf[:,None])
    combined=(np.median(logits,axis=1)>0)&(np.median(extra,axis=1)>conf)
    return {**{k:individual[:,j] for j,k in enumerate(FIELDS)},'majority':combined,'two_independent':individual.sum(1)>=2}


def run():
    frame,y,g,ids,folds,conf,base,masks,solo=data()
    n=len(y)
    _,cell=design(frame)
    configs=[contexts(frame,field) for field in FIELDS]
    cache,report={},{}
    for mode,fold in folds.items():
        scores=np.empty((len(frame),3,2))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(frame))
            assert not np.isin(g[t],frame.PassengerId.iloc[q].str[:4]).any()
            if k==8 and mode=='ordered':
                scores[q]=cache['random'][q]
            else:
                for j,(x,category) in enumerate(configs):
                    scores[q,j]=predict(x,category,cell,y,t,q)
        b=base[mode]
        row={}
        for label,action in policies(scores,b,conf).items():
            row[label]={s:count(action[:n],m,b[:n]!=y) for s,m in masks[mode].items()}
            row[label]['test']=int(action[n:].sum())
            row[label]['paying']=count(action[:n]&(cell[:n]>0),masks[mode]['all'],b[:n]!=y)
        cache[mode]=scores
        report[mode]=row
        print(mode,[(s,v['all'],v['hard'],v['test']) for s,v in row.items()],flush=True)
    out=ART/'nov29_registry_charge_state_dependence'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/registry_charge_state_dependence.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
