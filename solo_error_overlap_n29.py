"""Assess the attainable reach of four different views on the previously untouched solo errors."""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from age_hazard_evidence_n29 import data,ART,ROOT,FEES,count


def run():
    frame,y,g,ids,folds,conf,base,masks,solo=data();n=len(y)
    paid=frame[FEES].gt(0).any(axis=1).to_numpy()
    result={}
    for tag,fold in folds.items():
        b=base[tag];sgn=np.where(b,-1.,1.)
        new=[];changes=[];oppositions=[]
        for folder in ['age_hazard_evidence','ranked_service_identity','residual_solo_status','mixed_field_occlusion']:
            with np.load(ART/f'nov29_{folder}/aligned.npz') as z:
                np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
                a=z[tag+'_scores' if folder=='mixed_field_occlusion' else tag]
                eligible=z['eligible'] if 'eligible' in z else np.ones(len(ids),bool)
                if folder=='age_hazard_evidence':reference,alternative=a[:,1],a[:,2:4].mean(1)
                elif folder=='mixed_field_occlusion':reference,alternative=a[:,1],a[:,2]
                else:reference,alternative=a[:,1],a[:,3]
            new.append(np.where(eligible,alternative*sgn,0.))
            changes.append(np.where(eligible,(alternative-reference)*sgn,0.))
            oppositions.append(eligible&((alternative>=0)!=b))
        nt=np.column_stack(new);dt=np.column_stack(changes)
        votes=np.column_stack(oppositions).sum(1)
        x=np.c_[nt,dt,conf,b,paid,votes,nt*b[:,None]]
        wrong=b[:n]!=y;stats={}
        for name,pop in [('all_solo',masks[tag]['solo']),('persistent',masks[tag]['persistent_solo'])]:
            flag=np.zeros(n,bool)
            for k in range(8):
                rows=np.flatnonzero((fold==k)&pop&(votes[:n]>0))
                orders=np.unique(g[rows])
                if tag=='random':orders=np.random.default_rng(2932+k).permutation(orders)
                for block in np.array_split(orders,3):
                    val=np.isin(g[rows],block);t,q=rows[~val],rows[val]
                    if not len(q) or len(np.unique(wrong[t]))<2:continue
                    scale=StandardScaler().fit(x[t]);clf=LogisticRegression(C=.05,solver='newton-cholesky')
                    flag[q]=clf.fit(scale.transform(x[t]),wrong[t]).predict(scale.transform(x[q]))
            stats[name]=dict(rows=int(pop.sum()),errors=int(wrong[pop].sum()),
                any=count(votes[:n]>=1,pop,wrong),majority=count(votes[:n]>=3,pop,wrong),review=count(flag,pop,wrong),
                zero=count(votes[:n]>=1,pop&~paid[:n],wrong),paying=count(votes[:n]>=1,pop&paid[:n],wrong))
        result[tag]=stats;print(tag,stats,flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/solo_error_overlap_n29.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
