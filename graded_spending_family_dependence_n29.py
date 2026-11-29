"""Measure dependencies of spending amounts beyond the co-occurrence of two service families."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, FEES, count, tree
from coupled_service_champion_n29 import data
from coupled_service_families_n29 import design


def predict(x,amounts,y,t,q,quantiles):
    categories=[]
    for values in amounts.T:
        positive=values[t][values[t]>0]
        cuts=np.quantile(positive,quantiles)
        categories.append(np.where(values>0,1+np.searchsorted(cuts,values),0))
    a,b=categories
    bins=len(quantiles)+2
    target=bins*a+b
    model=tree().fit(np.c_[x[t],y[t]],target[t])
    prior=tree().fit(x[t],y[t]).predict(x[q],raw_score=True)
    aa,bb=a[q],b[q]
    indexes=np.arange(len(q))
    odds=[]
    for label in [False,True]:
        # Keep a common complete support even when a rare joint level is absent in a fold.
        matrix=np.zeros((len(q),bins*bins))
        matrix[:,model.classes_]=model.predict_proba(np.c_[x[q],np.full(len(q),label)])
        matrix=(matrix+1e-5)/(1+bins*bins*1e-5)
        matrix=matrix.reshape(len(q),bins,bins)
        joint=matrix[indexes,aa,bb]
        indep=matrix.sum(2)[indexes,aa]*matrix.sum(1)[indexes,bb]
        small=np.stack([matrix[:,0,0],matrix[:,0,1:].sum(1),matrix[:,1:,0].sum(1),matrix[:,1:,1:].sum((1,2))],axis=1).reshape(-1,2,2)
        sa=(aa>0).astype(int)
        sb=(bb>0).astype(int)
        presence=small[indexes,sa,sb]
        presence_ind=small.sum(2)[indexes,sa]*small.sum(1)[indexes,sb]
        odds.append(np.log(np.c_[joint,indep,presence,presence_ind]))
    ratio=odds[1]-odds[0]
    amount_excess=(ratio[:,0]-ratio[:,1])-(ratio[:,2]-ratio[:,3])
    return np.c_[prior+ratio[:,0],amount_excess]


def run():
    frame,y,g,ids,folds,conf,base,masks,solo=data()
    n=len(y)
    x,cell=design(frame)
    fees=frame[FEES].to_numpy()
    amounts=np.c_[np.nansum(fees[:,[1,2]],axis=1),np.nansum(fees[:,[0,3,4]],axis=1)]
    formats=[[.5],[1/3,2/3]]
    cache,report={},{}
    for mode,fold in folds.items():
        raw=np.empty((len(frame),2,2))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(ids))
            assert not np.isin(g[t],frame.PassengerId.iloc[q].str[:4]).any()
            if mode=='ordered' and k==8:
                raw[q]=cache['random'][q]
            else:
                for j,fmt in enumerate(formats):
                    raw[q,j]=predict(x,amounts,y,t,q,fmt)
        b=base[mode]
        sense=np.where(b,-1.,1.)[:,None]
        direction=sense*raw[:,:,0]
        change=sense*raw[:,:,1]
        paying=cell>0
        joint=paying&(direction>0).all(1)&(change.mean(1)>conf)
        both=joint&(change>0).all(1)
        row={}
        for name,flip in [('either_grid',paying&(direction.mean(1)>0)&(change.mean(1)>conf)),('both_grids',both)]:
            row[name]={s:count(flip[:n],m,b[:n]!=y) for s,m in masks[mode].items()}
            row[name]['test']=int(flip[n:].sum())
            row[name]['both_families']=count(flip[:n]&(cell[:n]==3),masks[mode]['all'],b[:n]!=y)
        report[mode]=row
        cache[mode]=raw
        print(mode,row['both_grids'],flush=True)
    out=ART/'nov29_graded_spending_family_dependence'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/graded_spending_family_dependence.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
