"""Integrate all possible service states in a single cabin/basket probability table per outcome."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from cabin_basket_champion_n29 import data
from coupled_service_families_n29 import design


def features(frame):
    cab=frame.Cabin.str.split('/',expand=True)
    location=(cab[0]+cab[2]).fillna('?')
    index,names=pd.factorize(location,sort=True)
    group=frame.PassengerId.str[:4]
    reg=pd.get_dummies(frame[['HomePlanet','Destination','CryoSleep','VIP']].astype('string').fillna('?'),dtype=float)
    x=np.c_[reg,frame.Age.fillna(-1),group.map(group.value_counts()),pd.to_numeric(group),frame[FEES].isna()]
    _,bill=design(frame)
    values=np.array(names,str)
    deck=np.array([s[0] for s in values])
    side=np.array([s[-1] for s in values])
    project=[np.eye(len(names)),(deck[:,None]==deck[None,:]).astype(float),
             (side[:,None]==side[None,:]).astype(float)]
    return x,index,bill,project


def density(model,x,width):
    pred=np.full((len(x),width),.00001)
    pred[:,model.classes_]+=model.predict_proba(x)
    return pred/pred.sum(1,keepdims=True)


def estimate(x,loc,bill,project,y,t,q):
    width=project[0].shape[0]
    prior=tree().fit(x[t],y[t]).predict(x[q],raw_score=True)
    xc=np.c_[x[t],y[t]]
    basket=tree().fit(xc,bill[t])
    eye=np.eye(4)
    placement=tree().fit(np.c_[xc,eye[bill[t]]],loc[t])
    masses=[]
    for cls in (False,True):
        xq=np.c_[x[q],np.full(len(q),cls)]
        weights=density(basket,xq,4)
        tables=np.stack([density(placement,np.c_[xq,np.tile(eye[v],(len(q),1))],width) for v in range(4)],axis=1)
        joint=tables*weights[:,:,None]
        np.testing.assert_allclose(joint.sum((1,2)),1.,atol=1e-8)
        i=np.arange(len(q))
        evidence=[]
        for matrix in project:
            observed=np.einsum('nl,nl->n',joint[i,bill[q]],matrix[loc[q]])
            independent=weights[i,bill[q]]*np.einsum('nl,nl->n',joint.sum(1),matrix[loc[q]])
            evidence.append(np.log(np.column_stack([observed,independent])))
        masses.append(np.stack(evidence,axis=1))
    odds=masses[1]-masses[0]
    return np.stack([prior[:,None]+odds[:,:,0],odds[:,:,0]-odds[:,:,1]],axis=2)


def policies(raw,b,conf,known):
    sign=np.where(b,-1.,1.)[:,None]
    full=raw[:,:,0]*sign
    delta=raw[:,:,1]*sign
    votes=(full>0)&(delta>conf[:,None])
    eligible=votes[:,0]
    return dict(whole_cabin=eligible,observed=eligible&known,record_missing=eligible&~known,
                full_and_marginals=eligible&votes[:,1:].all(1)&known,
                full_only=eligible&~votes[:,1:].any(1)&known)


def run():
    f,y,g,ids,folds,conf,parent,masks,solo=data()
    n=len(y)
    x,loc,bill,project=features(f)
    known=f.Cabin.notna().to_numpy()
    cache,report={},{}
    for tag,fold in folds.items():
        raw=np.empty((len(f),3,2))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(f))
            assert not np.isin(g[t],f.PassengerId.iloc[q].str[:4]).any()
            if k==8 and tag=='ordered':
                raw[q]=cache['random'][q]
            else:
                raw[q]=estimate(x,loc,bill,project,y,t,q)
        cache[tag]=raw
        b=parent[tag]
        rows={}
        for key,flag in policies(raw,b,conf,known).items():
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in masks[tag].items()}
            row['test']=int(flag[n:].sum())
            rows[key]=row
        report[tag]=rows
        print(tag,[(s,v['all'],v['hard'],v['test']) for s,v in rows.items()],flush=True)
    dst=ART/'nov29_coherent_berth_receipt_distribution'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/coherent_berth_receipt_distribution.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
