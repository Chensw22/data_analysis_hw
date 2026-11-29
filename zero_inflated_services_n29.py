"""Fit a structural no-spending component shared by all five services."""
import json

import numpy as np
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from honest_sequential_receipt_density_n28 import OUT,inputs,tied_six,classify
from marginal_service_patterns_n29 import FEES
from paired_view_interactions_n28 import matrices
from repeated_archive_misses_n26 import ART,ROOT,cohort,count
from verify_zero_receipt_density_n29 import apply,NAME,source


def logistic(x,target,weights,query):
    # Fractional class responsibilities in the structural-zero update.
    train=np.vstack([x,x])
    w=np.r_[weights*target,weights*(1-target)]
    model=LogisticRegression(C=.3,solver='newton-cholesky',max_iter=100)
    model.fit(train,np.repeat([1,0],len(x)),sample_weight=w)
    return model.decision_function(query)


def likelihood(gate,service,bills,mixture):
    observed=np.isfinite(bills);positive=bills>0
    logs=np.where(positive,-np.logaddexp(0,-service),-np.logaddexp(0,service))
    plain=(logs*observed).sum(axis=1)
    if not mixture:return plain
    structural=np.where(positive.any(axis=1),-np.inf,-np.logaddexp(0,-gate))
    return np.logaddexp(structural,plain-np.logaddexp(0,gate))


def conditional(x,bill,t,q,steps=10):
    joint=np.r_[t,q];train=x[t];apply_x=x[joint];b=bill[t]
    possible=~(b>0).any(axis=1)
    posterior=np.zeros(len(t)); out=[]
    for i in range(steps+1):
        structural=logistic(train,posterior,np.ones(len(t)),apply_x) if i else np.zeros(len(joint))
        independent=[]
        for j in range(5):
            visible=np.isfinite(b[:,j])
            independent.append(logistic(train[visible],(b[visible,j]>0).astype(float),(1-posterior[visible]),apply_x))
        service=np.column_stack(independent)
        if i in (0,steps):
            out.append(likelihood(structural[len(t):],service[len(t):],bill[q],i>0))
        if i==0:posterior=.6*possible
        else:
            prob=likelihood(structural[:len(t)],service[:len(t)],b,True)
            posterior=possible*np.exp(np.minimum(0,-np.logaddexp(0,-structural[:len(t)])-prob))
    return np.column_stack(out)


def run():
    frame,y,g,f,ids,_,_,seven,versions=inputs();n=len(y)
    six=tied_six(versions,seven,ids,y,f)
    known,fresh=cohort(frame.iloc[:n],y,f)[2:]
    reg,bill,berth,party=matrices(frame);x=np.c_[reg,berth,party]
    amounts=frame[FEES].to_numpy();zero=~(amounts>0).any(axis=1)
    b=six['random'][:,0]
    m=np.where(b,1.,-1.)*abs(logit(np.median(seven[:,1:4],axis=1).clip(.003,.997)))
    _,official,_=source(NAME,frame.iloc[n:])
    groups=frame.PassengerId.str[:4].to_numpy()
    with np.load(OUT/'aligned.npz') as old:
        np.testing.assert_array_equal(ids,old['ids'])
        ordered=old['ordered']
        base_scores={k:old[k+'_scores'] for k in ['random','ordered']}
    report,saved={},{}
    for tag,fold in [('random',f),('ordered',ordered)]:
        same=(six[tag]==b[:,None]).all(1)
        base=six[tag][:,-1]^apply(base_scores[tag],m,b,zero,same)
        np.testing.assert_array_equal(base[n:],official)
        score=np.empty((len(ids),3))
        for k in range(9):
            tr=np.flatnonzero(fold!=k);q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(ids))
            assert not np.isin(groups[tr],groups[q]).any()
            if tag=='ordered' and k==8:score[q]=saved['random'][q];continue
            prior=classify(x,y,tr,q)
            conditional_ll=[conditional(x,amounts,tr[y[tr]==c],q) for c in [False,True]]
            score[q,:2]=prior[:,None]+conditional_ll[1]-conditional_ll[0]
            score[q,2]=classify(np.c_[x,bill],y,tr,q)
        prior,structural,direct=score.T
        margin=np.where(base,1.,-1.)*abs(m)
        edit=((structural>=0)!=base)&((margin+structural-prior>=0)!=base)
        group=same&(base==b)
        wrong=y!=base[:n]
        scopes=dict(all=known,all_agree=known&group[:n],seven=known&group[:n]&((seven[:n]>=.5)==b[:n,None]).all(1),fresh=known&fresh)
        row={}
        for key,flag in [('all',edit),('zero',edit&zero),('positive',edit&~zero),('confirmed',edit&((direct>=0)!=base))]:
            row[key]={s:count(flag[:n],v,wrong) for s,v in scopes.items()}
            row[key].update(test=int(flag[n:].sum()),test_common=int((flag[n:]&group[n:]).sum()))
        report[tag]=row;saved[tag]=score
        print(tag,row,flush=True)
    dest=ART/'nov29_zero_inflated_services';dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/'aligned.npz',ids=ids,y=y,fold=f,**saved)
    (ROOT/'reports/nov23_matched_learning_curve/zero_inflated_services.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
