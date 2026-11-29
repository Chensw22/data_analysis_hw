"""Marginalize absent service indicators in a class-conditional binary receipt model."""
import json
from itertools import product

import numpy as np
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from honest_sequential_receipt_density_n28 import inputs,tied_six,design,classify,FEES
from repeated_archive_misses_n26 import ART,ROOT,count,cohort


def features(x,history):
    if history.shape[1]==0:return x
    return np.column_stack([x,history, *[history*x[:,j,None] for j in range(min(5,x.shape[1]))]])


def path_score(x,raw,t,q,y,order,independent):
    states=np.asarray(list(product([0,1],repeat=5)),dtype=float)
    observed=raw>=0
    allowed=np.all((~observed[q,None,:])|(raw[q,None,:]==states),axis=2)
    likelihood=[]
    for label in [False,True]:
        logp=np.zeros((len(q),len(states)))
        for step,col in enumerate(order):
            prev=[] if independent else order[:step]
            keep=t[(y[t]==label)&observed[t][:,[col,*prev]].all(axis=1)]
            mdl=LogisticRegression(C=.3,solver='newton-cholesky').fit(features(x[keep],raw[keep][:,prev]),raw[keep,col])
            for code in product([0.,1.],repeat=len(prev)):
                choose=(states[:,prev]==np.array(code)).all(axis=1)
                v=features(x[q],np.broadcast_to(code,(len(q),len(prev))))
                s=mdl.decision_function(v)
                logp[:,choose]+=(s[:,None]*states[choose,col]-np.logaddexp(0,s)[:,None])
        mass=np.exp(logp)
        np.testing.assert_allclose(mass.sum(axis=1),1.,atol=1.e-10)
        likelihood.append(np.log((mass*allowed).sum(axis=1).clip(1.e-12)))
    return likelihood[1]-likelihood[0]


def run():
    frame,y,g,f,ids,_,_,seven,old=inputs();n=len(y)
    six=tied_six(old,seven,ids,y,f);base=six['random'][:,0]
    known,fresh=cohort(frame.iloc[:n],y,f)[2:]
    x,amounts=design(frame)
    x[:,-3:]/=np.array([35.,1000.,4.])
    raw=np.where(np.isnan(amounts),-1.,amounts>0)
    paid=(raw>0).any(axis=1)
    margin=np.where(base,1.,-1.)*abs(logit(np.median(seven[:,1:4],axis=1).clip(.003,.997)))
    groups=frame.PassengerId.str[:4].to_numpy()
    ordered=np.zeros(n,int)
    for i,b in enumerate(np.array_split(np.unique(g),8)):ordered[np.isin(g,b)]=i
    saved={};report={}
    for tag,fold in [('random',f),('ordered',ordered)]:
        scores=np.empty((len(frame),4))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(ids))
            assert not np.isin(groups[t],groups[q]).any()
            if k==8 and tag=='ordered':
                scores[q]=saved['random'][q];continue
            prior=classify(x,y,t,q)
            for j,(path,independent) in enumerate([(list(range(5)),True),(list(range(5)),False),(list(reversed(range(5))),False)]):
                scores[q,j]=prior+path_score(x,raw,t,q,y,path,independent)
            scores[q,3]=classify(np.c_[x,raw],y,t,q)
        signed=(scores>=0)!=base[:,None]
        cross=signed[:,1:3].all(1)&((margin+scores[:,1:3].mean(1)-scores[:,0]>=0)!=base)
        common=(six[tag]==base[:,None]).all(1)
        scope={'all':known,'six':known&common[:n],'six_seven':known&common[:n]&((seven[:n]>=.5)==base[:n,None]).all(1),
               'new_orders':known&fresh}
        row={}
        for name,flag in [('conditional',cross),('conditional_zero',cross&~paid),('direct_confirmed',cross&signed[:,3]),('unfiltered',signed[:,1:3].all(1))]:
            row[name]={a:count(flag[:n],m,base[:n]!=y) for a,m in scope.items()}
            row[name].update(test=int(flag[n:].sum()),test_six=int((flag[n:]&common[n:]).sum()))
        print(tag,row,flush=True);report[tag]=row;saved[tag]=scores
    out=ART/'nov29_marginal_service_patterns';out.mkdir(exist_ok=True)
    np.savez_compressed(out/'aligned.npz',ids=ids,y=y,fold=f,**saved)
    (ROOT/'reports/nov23_matched_learning_curve/marginal_service_patterns.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
