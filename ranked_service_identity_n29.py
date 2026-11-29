"""Infer outcomes from service identities conditional on the sorted observed charges."""
import json
import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import data,tree,FEES,ART,ROOT,count
from paired_view_interactions_n28 import matrices


def log_mass(features,amount,rank,y,t,q,history):
    logp=np.zeros((len(q),2))
    for step in range(5):
        tr=t[np.isfinite(amount[t,step])&(amount[t,step]>0)]
        hold=np.flatnonzero(amount[q,step]>0)
        if not len(hold):continue
        # One final remaining service is forced by the previous four identities.
        if step==4:continue
        used=np.column_stack([(rank[:,:step]==j).any(axis=1) for j in range(5)])
        x=np.c_[features,used] if history else features
        train=np.c_[x[tr],y[tr]]
        model=tree().fit(train,rank[tr,step])
        for label in (0,1):
            rows=q[hold];p=np.full((len(hold),5),1.e-6)
            p[:,model.classes_]=model.predict_proba(np.c_[x[rows],np.full(len(rows),label)])
            p=np.where(used[rows],0.,p);p/=p.sum(1)[:,None]
            logp[hold,label]+=np.log(p[np.arange(len(hold)),rank[rows,step]].clip(1.e-9))
    return logp[:,1]-logp[:,0]


def run():
    frame,y,g,ids,folds,conf,parents,masks,solo=data()
    n=len(y); reg,_,berth,_=matrices(frame)
    values=frame[FEES].to_numpy();complete=np.isfinite(values).all(1)
    rank=np.argsort(-np.nan_to_num(values),axis=1,kind='stable')
    amount=np.take_along_axis(values,rank,axis=1)
    tied=((amount[:,1:]==amount[:,:-1])&(amount[:,1:]>0)).any(1)
    eligible=complete&~tied&(amount[:,0]>0)
    x=np.c_[reg,berth,solo,np.log1p(np.nan_to_num(amount))]
    named=np.c_[x,np.log1p(np.nan_to_num(values))]
    saved={};report={}
    for tag,fold in folds.items():
        scores=np.zeros((len(ids),4))
        for k in range(9):
            t=np.flatnonzero((fold!=k)&eligible[:n]);q=np.flatnonzero((fold==k)&eligible[:n]) if k<8 else n+np.flatnonzero(eligible[n:])
            if k==8 and tag=='ordered':scores[q]=saved['random'][q];continue
            assert not np.isin(g[t],frame.PassengerId.iloc[q].str[:4]).any()
            prior=tree().fit(x[t],y[t]).predict(x[q],raw_score=True)
            direct=tree().fit(named[t],y[t]).predict(named[q],raw_score=True)
            scores[q]=np.column_stack([prior,direct,*[prior+log_mass(x,amount,rank,y,t,q,h) for h in [False,True]]])
        b=parents[tag];margin=np.where(b,1.,-1.)*conf
        prior,direct,ind,joint=scores.T
        opposite=((joint>=0)!=b)&eligible
        inc=opposite&((margin+joint-direct>=0)!=b)
        dep=opposite&((margin+joint-ind>=0)!=b)
        row={}
        for key,flag in [('direct',opposite),('rank_over_tree',inc),('order_dependence',dep),
                         ('both',inc&dep),('solo_joint',solo&inc&((ind>=0)!=b))]:
            row[key]={s:count(flag[:n],m,b[:n]!=y) for s,m in masks[tag].items()}
            row[key]['test']=int(flag[n:].sum())
        saved[tag]=scores;report[tag]=row
        print(tag,row['both'],row['solo_joint'],flush=True)
    out=ART/'nov29_ranked_service_identity';out.mkdir(exist_ok=True)
    np.savez_compressed(out/'aligned.npz',ids=ids,y=y,eligible=eligible,**saved)
    (ROOT/'reports/nov23_matched_learning_curve/ranked_service_identity.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
