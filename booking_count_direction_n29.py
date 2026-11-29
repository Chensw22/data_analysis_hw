"""Evaluate whether held-out booking count errors identify individual passenger mistakes."""
import json

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from verify_zero_receipt_density_n29 import NAME,source,apply
from honest_sequential_receipt_density_n28 import OUT,inputs,tied_six,FEES
from repeated_archive_misses_n26 import ART,ROOT,count,cohort


def estimate(x,y,t,q):
    prior=(y[t].sum()+1)/(len(t)+2)
    if len(t)<15 or np.unique(y[t]).size<2:return np.full(len(q),prior)
    scaler=StandardScaler().fit(x[t])
    model=LogisticRegression(C=.12,solver='newton-cholesky').fit(scaler.transform(x[t]),y[t])
    return model.predict_proba(scaler.transform(x[q]))[:,1]


def run():
    frame,y,g,f,ids,_,_,seven,v=inputs();n=len(y);b=v['random'][:,0]
    known,fresh=cohort(frame.iloc[:n],y,f)[2:]
    six=tied_six(v,seven,ids,y,f)
    zero=~frame[FEES].gt(0).any(axis=1).to_numpy()
    margin=np.where(b,1.,-1.)*abs(logit(np.median(seven[:,1:4],axis=1).clip(.003,.997)))
    _,truth,_=source(NAME,frame.iloc[n:])
    unique,inv,size=np.unique(g,return_inverse=True,return_counts=True)
    complete=np.bincount(inv,weights=known)==size
    with np.load(OUT/'aligned.npz') as z: ordered=z['ordered']
    result={}
    for tag,outer in [('random',f),('ordered',ordered)]:
        with np.load(OUT/'aligned.npz') as z:density=z[tag+'_scores']
        agree=(six[tag]==b[:,None]).all(1)
        base=six[tag][:,-1]^apply(density,margin,b,zero,agree)
        np.testing.assert_array_equal(base[n:],truth)
        all_agree=agree[:n]&(base[:n]==b[:n])
        seven_agree=((seven[:n]>=.5)==base[:n,None]).all(1)
        yhat=base[:n]
        sign=np.sign(np.bincount(inv,weights=y.astype(float)-yhat))
        strengths=logit(seven[:n].clip(.003,.997))*np.where(yhat,-1.,1.)[:,None]
        x=np.c_[zero[:n],yhat,strengths.mean(1),strengths.max(1),strengths.min(1),
                frame.CryoSleep.eq(True).to_numpy()[:n],frame.Age.fillna(28).to_numpy()[:n]/40]
        pool=np.flatnonzero(complete&(size>1))
        by_group=[np.flatnonzero(inv==k) for k in pool]
        attrs=[];selected=[];parents=[];actions=[]
        for j,rows in enumerate(by_group):
            parts=[len(rows), yhat[rows].sum(),*x[rows].mean(0)]
            for side in [False,True]:
                subset=rows[yhat[rows]==side]
                parts.extend(x[subset].mean(0) if len(subset) else np.zeros(x.shape[1]))
                if len(subset):
                    member=subset[np.argmax(strengths[subset].mean(1))]
                    selected.append(member);parents.append(j);actions.append(1 if not side else -1)
            attrs.append(parts)
        attrs=np.array(attrs);selected=np.array(selected);parents=np.array(parents);actions=np.array(actions)
        correct=y[selected]!=yhat[selected]
        full=np.c_[attrs[parents],actions,x[selected]]
        desired=sign[pool][parents]==actions
        flags={k:np.zeros(n,bool) for k in ['direct','count_factorized','oracle_count']}
        allowed=(sign[pool][parents]==actions)
        flags['oracle_count'][selected[allowed]]=True
        parts=np.array([outer[r[0]] for r in by_group])
        for k in range(8):
            group_indices=np.flatnonzero(parts==k)
            if tag=='random':group_indices=np.random.default_rng(29182+k).permutation(group_indices)
            for hold in np.array_split(group_indices,3):
                t=np.flatnonzero((parts[parents]==k)&~np.isin(parents,hold))
                q=np.flatnonzero(np.isin(parents,hold))
                assert not np.isin(g[selected[t]],g[selected[q]]).any()
                direct=estimate(full,correct,t,q)
                pc=estimate(full,desired,t,q)
                pos=estimate(full,correct,t[desired[t]],q)
                neg=estimate(full,correct,t[~desired[t]],q)
                for label,prob in [('direct',direct),('count_factorized',pc*pos+(1-pc)*neg)]:
                    flags[label][selected[q[prob>.5]]]=True
        scopes={'all':known,'six_plus_best':known&all_agree,'also_seven':known&all_agree&seven_agree,'fresh':known&fresh}
        result[tag]={k:{s:count(flag,m,yhat!=y) for s,m in scopes.items()} for k,flag in flags.items()}
        print(tag,result[tag],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/booking_count_direction.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
