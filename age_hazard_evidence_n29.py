"""Infer individual outcomes from age likelihood under two transport hypotheses."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits

from group_unreached_errors_n29 import ART,ROOT,inputs,tied_six,FEES,cohort,source,NAME,apply,OUT
from repeated_archive_misses_n26 import count


def data():
    frame,y,g,f,ids,_,_,seven,old=inputs();n=len(y)
    six=tied_six(old,seven,ids,y,f);d=six['random'][:,0]
    margin=np.where(d,1.,-1.)*abs(logit(np.median(seven[:,1:4],axis=1).clip(.003,.997)))
    zero=~frame[FEES].gt(0).any(axis=1).to_numpy()
    known,fresh=cohort(frame.iloc[:n],y,f)[2:];_,actual,_=source(NAME,frame.iloc[n:])
    groups=frame.PassengerId.str[:4];solo=groups.map(groups.value_counts()).eq(1).to_numpy()
    with np.load(OUT/'aligned.npz') as z:
        ordered=z['ordered'];density={s:z[s+'_scores'] for s in six}
    base={};masks={}
    for s,v in six.items():
        current=v[:,-1]^apply(density[s],margin,d,zero,(v==d[:,None]).all(1))
        np.testing.assert_array_equal(current[n:],actual)
        shared=(v==current[:,None]).all(1)
        hard=shared&((seven>=.5)==current[:,None]).all(1)
        views=[density[s][:,3:].mean(1)]
        for folder in ['nov28_paired_view_interactions','nov29_marginal_service_patterns','nov29_zero_inflated_services']:
            with np.load(ART/folder/'aligned.npz') as z:
                np.testing.assert_array_equal(z['ids'],ids);a=z[s]
                views.append(a[:,1].mean(1) if a.ndim==3 else (a[:,1:3].mean(1) if 'patterns' in folder else a[:,1]))
        unchallenged=hard&((np.column_stack(views)>=0)==current[:,None]).all(1)
        base[s]=current
        masks[s]=dict(all=known,solo=known&solo[:n],shared=known&shared[:n],hard=known&hard[:n],
                      persistent_solo=known&unchallenged[:n]&solo[:n],new_orders=known&fresh)
    return frame,y,g,ids,{'random':f,'ordered':ordered},abs(margin),base,masks,solo


def tree():
    return lgb.LGBMClassifier(n_estimators=140,num_leaves=15,min_child_samples=38,learning_rate=.055,
                              reg_lambda=4,verbosity=-1,n_jobs=2,force_col_wise=True)


def design(frame):
    cab=frame.Cabin.str.split('/',expand=True)
    cat=pd.get_dummies(pd.DataFrame(dict(origin=frame.HomePlanet,destination=frame.Destination,sleep=frame.CryoSleep,
        vip=frame.VIP,deck=cab[0],side=cab[2])).astype('string').fillna('?'),dtype=float)
    bills=frame[FEES]
    group=frame.PassengerId.str[:4]
    return np.c_[cat,np.log1p(bills.fillna(0)),bills.isna(),pd.to_numeric(cab[1]).fillna(-1),group.map(group.value_counts())]


def evidence(x,age,y,train,q,edges):
    # A discrete age hazard gives a normalized distribution for each hypothetical outcome.
    cuts=np.digitize(age,edges)
    train=train[np.isfinite(age[train])]
    stages=np.arange(len(edges))
    row,stage=np.where(stages[None,:]<=cuts[train,None])
    design=np.c_[x[train[row]],stage,y[train[row]]]
    model=tree().fit(design,stage==cuts[train[row]])
    rows,stage=np.where(stages[None,:]<=cuts[q,None])
    odds=[]
    for label in [0,1]:
        scores=model.predict(np.c_[x[q[rows]],stage,np.full(len(rows),label)],raw_score=True)
        logprob=np.where(stage==cuts[q[rows]],-np.logaddexp(0,-scores),-np.logaddexp(0,scores))
        odds.append(np.bincount(rows,weights=logprob,minlength=len(q)))
    return np.where(np.isfinite(age[q]),odds[1]-odds[0],0.)


def run():
    frame,y,g,ids,folds,confidence,base,masks,solo=data();n=len(y)
    x=design(frame);age=frame.Age.to_numpy();xa=np.c_[x,np.nan_to_num(age,nan=-1)]
    dest=ART/'nov29_age_hazard_evidence';dest.mkdir(exist_ok=True)
    saved={};report={}
    for tag,fold in folds.items():
        scores=np.empty((len(ids),5))
        for k in range(9):
            t=np.flatnonzero(fold!=k);q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(ids))
            if k==8 and tag=='ordered':scores[q]=saved['random'][q];continue
            assert not np.intersect1d(frame.PassengerId.iloc[q].str[:4],g[t]).size
            prior=tree().fit(x[t],y[t]).predict(x[q],raw_score=True)
            direct=tree().fit(xa[t],y[t]).predict(xa[q],raw_score=True)
            alt=[prior+evidence(x,age,y,t,q,edges) for edges in [np.arange(4,77,4),np.arange(2,77,4)]]
            solo_view=prior+evidence(x,age,y,t[solo[t]],q,np.arange(4,77,4))
            scores[q]=np.column_stack([prior,direct,*alt,solo_view])
        saved[tag]=scores
        ref=base[tag];margin=np.where(ref,1.,-1.)*confidence
        ordinary,standard,left,right,only=scores.T
        joined=(left+right)/2
        changed=((joined>=0)!=ref)&((margin+joined-standard>=0)!=ref)
        stable=changed&((left>=0)!=ref)&((right>=0)!=ref)
        rules=dict(direct=(joined>=0)!=ref,increment=changed,solo_replication=solo&stable&((only>=0)!=ref),
                   age_over_prior=stable&((margin+joined-ordinary>=0)!=ref))
        report[tag]={'scopes':{},'native_accuracy':((scores[:n]>=0)==y[:,None]).mean(0).tolist()}
        for name,flag in rules.items():
            row={s:count(flag[:n],m,ref[:n]!=y) for s,m in masks[tag].items()}
            row['test']=int(flag[n:].sum());report[tag]['scopes'][name]=row
        print(tag,report[tag]['scopes']['solo_replication'],flush=True)
    np.savez_compressed(dest/'aligned.npz',ids=ids,y=y,**saved)
    (ROOT/'reports/nov23_matched_learning_curve/age_hazard_evidence.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
