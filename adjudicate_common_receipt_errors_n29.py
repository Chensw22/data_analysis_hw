"""Measure complementary coverage and validate a booking-held adjudicator for four new likelihood views."""
import json
import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from honest_sequential_receipt_density_n28 import OUT,inputs,tied_six,FEES
from repeated_archive_misses_n26 import ART,ROOT,count,cohort
from verify_zero_receipt_density_n29 import apply,source,NAME


def run():
    frame,y,g,f,ids,_,_,seven,old=inputs();n=len(y)
    known,fresh=cohort(frame.iloc[:n],y,f)[2:]
    groups=frame.PassengerId.str[:4].to_numpy()
    six=tied_six(old,seven,ids,y,f)
    b=six['random'][:,0]
    margin=np.where(b,1.,-1.)*abs(logit(np.median(seven[:,1:4],axis=1).clip(.003,.997)))
    zero=~frame[FEES].gt(0).any(axis=1).to_numpy()
    _,actual,_=source(NAME,frame.iloc[n:])
    with np.load(OUT/'aligned.npz') as z:ordered=z['ordered']
    result={}
    for tag,parts in [('random',f),('ordered',ordered)]:
        sources=[]
        for d in [OUT,ART/'nov28_paired_view_interactions',ART/'nov29_marginal_service_patterns',ART/'nov29_zero_inflated_services']:
            with np.load(d/'aligned.npz') as z:
                np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
                np.testing.assert_array_equal(z['fold'],f);sources.append(z[tag+'_scores' if d==OUT else tag])
        density,interactions,patterns,inflation=sources
        same=(six[tag]==b[:,None]).all(1)
        base=six[tag][:,-1]^apply(density,margin,b,zero,same)
        np.testing.assert_array_equal(base[n:],actual)
        wrong=base[:n]!=y
        orient=np.where(base,-1.,1.)[:,None]
        logits=np.column_stack([density[:,3:].mean(1),interactions[:,1].mean(1),patterns[:,1:3].mean(1),inflation[:,1]])*orient
        relative=logits-np.column_stack([density[:,2],interactions[:,0].mean(1),patterns[:,0],inflation[:,0]])*orient
        agree=same&(base==b)
        hard=agree&((seven>=.5)==base[:,None]).all(1)
        k=(logits>0).sum(1)
        # Scores with shared registration inputs are correlated. Fit their contributions
        # together; the extra held bookings never contribute outcomes to the fit.
        x=np.c_[logits,relative,zero,base,abs(margin),k,logits*zero[:,None],logits*base[:,None]]
        proposal=np.zeros(n,bool)
        for i in range(8):
            pool=np.flatnonzero((parts==i)&known&agree[:n]&(k[:n]>0))
            order=np.unique(g[pool])
            if tag=='random':order=np.random.default_rng(2900+i).permutation(order)
            for subset in np.array_split(order,4):
                held=np.isin(g[pool],subset);t,q=pool[~held],pool[held]
                assert not np.isin(groups[t],groups[q]).any()
                scaler=StandardScaler().fit(x[t]);model=LogisticRegression(C=.05,solver='newton-cholesky')
                model.fit(scaler.transform(x[t]),wrong[t]);proposal[q]=model.predict(scaler.transform(x[q]))
        row={}
        for scope,m in [('all_six_and_best',known&agree[:n]),('also_seven',known&hard[:n]),('fresh',known&fresh&agree[:n])]:
            row[scope]=dict(size=int(m.sum()),errors=int((m&wrong).sum()),
                 vote_counts=[dict(votes=j,wrong=int((m&wrong&(k[:n]==j)).sum()),correct=int((m&~wrong&(k[:n]==j)).sum())) for j in range(5)],adjudicated=count(proposal,m,wrong))
        result[tag]=row;print(tag,row['also_seven'],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/adjudicate_common_receipt_errors.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
