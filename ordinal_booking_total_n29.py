"""Predict a whole booking's count distribution, then update passenger odds conditional on that count."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from honest_sequential_receipt_density_n28 import OUT,inputs,tied_six,classify,FEES
from paired_view_interactions_n28 import matrices
from repeated_archive_misses_n26 import ART,ROOT,cohort,count
from verify_zero_receipt_density_n29 import NAME,source,apply


def distribution(p):
    pmf=np.ones(1)
    for v in p:pmf=np.convolve(pmf,[1-v,v])
    return pmf


def prepare(x,ids,y):
    memberships=list(pd.Series(np.arange(len(ids))).groupby([s[:4] for s in ids]).apply(np.array))
    order=np.empty(len(ids),int);query_vectors=[];event=[];group_id=[];slices=[]
    for j,members in enumerate(memberships):
        order[members]=j
        size=len(members)
        aggregate=np.r_[size,x[members].mean(axis=0),x[members].std(axis=0)]
        first=len(query_vectors)
        for limit in range(size):
            query_vectors.append(np.r_[aggregate,limit,limit/size,(size-limit)/size])
            group_id.append(j)
            event.append(y[members].sum()>limit if members.max()<len(y) else False)
        slices.append(slice(first,len(query_vectors)))
    return memberships,order,np.array(query_vectors),np.array(event),np.array(group_id),slices


def run():
    frame,y,g,f,ids,_,_,seven,versions=inputs();n=len(y)
    six=tied_six(versions,seven,ids,y,f);b=six['random'][:,0]
    known,fresh=cohort(frame.iloc[:n],y,f)[2:];zero=~frame[FEES].gt(0).any(axis=1).to_numpy()
    m=np.where(b,1.,-1.)*abs(logit(np.median(seven[:,1:4],axis=1).clip(.003,.997)))
    x=np.column_stack(matrices(frame))
    groups,order,design,target,map_order,slices=prepare(x,ids,y)
    _,official,_=source(NAME,frame.iloc[n:])
    with np.load(OUT/'aligned.npz') as z:
        ordered=z['ordered'];arch={k:z[k+'_scores'] for k in ['random','ordered']}
    report,saved={},{}
    for tag,part in [('random',f),('ordered',ordered)]:
        same=(six[tag]==b[:,None]).all(1)
        base=six[tag][:,-1]^apply(arch[tag],m,b,zero,same)
        np.testing.assert_array_equal(base[n:],official)
        scores=np.empty((len(ids),2));loss=[]
        for k in range(9):
            t=np.flatnonzero(part!=k);q=np.flatnonzero(part==k) if k<8 else np.arange(n,len(ids))
            if k==8 and tag=='ordered':scores[q]=saved['random'][q];continue
            assert not np.isin(order[t],order[q]).any()
            membership=np.unique(order[q])
            tr=np.isin(map_order,order[t]);val=np.isin(map_order,membership)
            clf=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,min_samples_leaf=28,l2_regularization=5,early_stopping=False)
            clf.fit(design[tr],target[tr])
            probs=np.zeros(len(target));probs[val]=clf.predict_proba(design[val])[:,1]
            scores[q,0]=classify(x,y,t,q);scores[q,1]=scores[q,0]
            for j in membership:
                members=groups[j];size=len(members)
                if size==1:continue
                p=expit(scores[members,0]).clip(.005,.995)
                initial=distribution(p)
                survival=np.minimum.accumulate(probs[slices[j]])
                pmf=-np.diff(np.r_[1.,survival,0.])
                # Shrink the empirical count prediction toward the independent count distribution.
                joint=.5*pmf+.5*initial
                weights=joint/initial
                revised=[]
                for i,v in enumerate(p):
                    remainder=distribution(np.delete(p,i))
                    revised.append(v*np.dot(remainder,weights[1:]))
                np.testing.assert_allclose(sum(revised),joint@np.arange(size+1),atol=1e-7)
                scores[members,1]=logit(np.clip(revised,.001,.999))
                if k<8:
                    truth=y[members].sum()
                    loss.append(-np.log([initial[truth],joint[truth]]))
        original,new=scores.T
        vote=((new>=0)!=base)&((np.where(base,1,-1)*abs(m)+new-original>=0)!=base)
        eligible=same&(base==b);wrong=base[:n]!=y
        scopes=dict(all=known,all_agree=known&eligible[:n],also_seven=known&eligible[:n]&((seven[:n]>=.5)==base[:n,None]).all(1),fresh=known&fresh)
        rows={}
        for name,flag in [('increment',vote),('changes_member',vote&((original>=0)==base)),
                          ('no_spending',vote&zero),('positive_spending',vote&~zero)]:
            rows[name]={s:count(flag[:n],mask,wrong) for s,mask in scopes.items()}
            rows[name].update(test=int(flag[n:].sum()),test_common=int((flag[n:]&eligible[n:]).sum()))
        report[tag]=dict(scopes=rows,booking_log_loss=np.mean(loss,axis=0).tolist());saved[tag]=scores
        print(tag,report[tag],flush=True)
    dest=ART/'nov29_ordinal_booking_total';dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/'aligned.npz',ids=ids,y=y,fold=f,**saved)
    (ROOT/'reports/nov23_matched_learning_curve/ordinal_booking_total.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
