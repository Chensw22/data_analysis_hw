"""Compare group-aware probability of no observed service charges to separate zero probabilities."""
import json

import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,FEES,count,data,tree
from paired_view_interactions_n28 import matrices


def evidence(context,receipt,y,solo,t,q):
    complete=~np.isnan(receipt).any(axis=1)
    bank=t[complete[t]]
    event=(receipt<=0)
    # For naturally missing fields only the observed subset is evidence. Estimate
    # the joint and independent probabilities for precisely that subset.
    query_masks=np.isfinite(receipt[q])
    output=np.zeros((len(q),3))
    def predict(cols,joint,bank):
        outcome=event[:,cols].all(axis=1) if joint else event[:,cols[0]]
        model=tree().fit(np.c_[context[bank],y[bank]],outcome[bank])
        return np.column_stack([model.predict_proba(np.c_[context[q],np.full(len(q),v)])[:,1].clip(.002,.998)
                                for v in (False,True)])
    singles=[predict([i],False,bank) for i in range(5)]
    full=np.log(singles[0])*0
    for j,p in enumerate(singles):full+=np.where(query_masks[:,j,None],np.log(p),0.)
    output[:,0]=full[:,1]-full[:,0]
    for mask in np.unique(query_masks,axis=0):
        cols=np.flatnonzero(mask)
        if not len(cols):continue
        selected=np.all(query_masks==mask,axis=1)
        for j,tr in enumerate([bank,bank[solo[bank]]]):
            prob=predict(cols,True,tr)[selected]
            output[selected,j+1]=np.log(prob[:,1]/prob[:,0])
    return output


def run():
    frame,y,g,ids,folds,conf,base,masks,solo=data();n=len(y)
    reg,_,berth,_=matrices(frame)
    # Keep payments out of the evidence prior, including payments by the query passenger.
    group=frame.PassengerId.str[:4];x=np.c_[reg,berth,np.log1p(group.map(group.value_counts()))]
    bills=frame[FEES].to_numpy();zero=~(bills>0).any(axis=1)
    report,saved={},{}
    for tag,fold in folds.items():
        scores=np.zeros((len(ids),4))
        for k in range(9):
            tr=np.flatnonzero(fold!=k)
            q=np.flatnonzero((fold==k)&zero[:n]) if k<8 else n+np.flatnonzero(zero[n:])
            if k==8 and tag=='ordered':scores[q]=saved['random'][q];continue
            assert not np.isin(g[tr],group.iloc[q]).any()
            initial=tree().fit(x[tr],y[tr]).predict(x[q],raw_score=True)
            quality=evidence(x,bills,y,solo,tr,q)
            scores[q]=np.column_stack([initial,initial[:,None]+quality])
        prior,ind,joint,indiv=scores.T
        b=base[tag];margin=np.where(b,1.,-1.)*conf
        changes=zero&((joint>=0)!=b)&((margin+joint-ind>=0)!=b)
        rules=dict(joint=changes,registration_confirms=changes&((prior>=0)!=b),solo_both=changes&solo&((indiv>=0)!=b),
                   solo_increment=changes&solo&((margin+indiv-ind>=0)!=b))
        row={}
        for label,flag in rules.items():
            row[label]={s:count(flag[:n],m,b[:n]!=y) for s,m in masks[tag].items()}
            row[label]['test']=int(flag[n:].sum())
        saved[tag]=scores;report[tag]=row;print(tag,row['solo_both'],flush=True)
    out=ART/'nov29_simultaneous_service_absence';out.mkdir(exist_ok=True)
    np.savez_compressed(out/'aligned.npz',ids=ids,y=y,**saved)
    (ROOT/'reports/nov23_matched_learning_curve/simultaneous_service_absence.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
