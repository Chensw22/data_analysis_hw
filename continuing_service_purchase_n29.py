"""Evaluate the joint evidence of continuing to use services after the first observed purchase."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from age_hazard_evidence_n29 import ART,ROOT,count,data,tree,FEES
from conditional_basket_stop_n29 import layouts


def likelihood(x,remainder,core,y,t,q):
    # Compare P(at least one additional service) to 1-product(P(no service j)).
    prior=tree().fit(x[t],y[t]).predict(x[q],raw_score=True)
    def prob(t,target):
        model=tree().fit(np.c_[x[t],y[t]],target[t])
        return np.column_stack([model.predict_proba(np.c_[x[q],np.full(len(q),s)])[:,1].clip(.002,.998) for s in [0,1]])
    actual=prob(t,~remainder.any(axis=1))
    independent=np.ones_like(actual)
    for j in range(5):
        pred=prob(t[~core[t,j]],~remainder[:,j])
        independent*=np.where(core[q,j,None],1,pred)
    further=remainder[q].any(axis=1)[:,None]
    def update(p):
        observed=np.where(further,1-p,p).clip(.002,1.)
        return np.log(observed[:,1]/observed[:,0])
    return np.column_stack([prior,prior+update(independent),prior+update(actual)])


def run():
    frame,y,g,ids,folds,conf,base,masks,solo=data();n=len(y)
    report={k:{} for k in folds};saved={}
    for depth in [1,2]:
        x,rem,core,eligible,stopped=layouts(frame,depth)
        for tag,fold in folds.items():
            key=tag+str(depth);scores=np.zeros((len(ids),3))
            for k in range(9):
                t=np.flatnonzero(eligible[:n]&(fold!=k))
                q=np.flatnonzero(eligible[:n]&(fold==k)) if k<8 else n+np.flatnonzero(eligible[n:])
                if k==8 and tag=='ordered':scores[q]=saved['random'+str(depth)][q];continue
                assert not np.isin(g[t],frame.PassengerId.iloc[q].str[:4]).any()
                scores[q]=likelihood(x,rem,core,y,t,q)
            b=base[tag];prior,ind,joint=scores.T;delta=joint-ind
            oppose=eligible&((joint>=0)!=b)&((np.where(b,1.,-1.)*conf+delta>=0)!=b)
            for name,flag in [('continue',oppose&~stopped),('confirmed_continue',oppose&~stopped&((prior>=0)!=b)),
                             ('stop',oppose&stopped)]:
                r={s:count(flag[:n],m,b[:n]!=y) for s,m in masks[tag].items()}
                r['test']=int(flag[n:].sum());report[tag][str(depth)+'_'+name]=r
            saved[key]=scores
            print(key,report[tag][str(depth)+'_continue'],flush=True)
    out=ART/'nov29_continuing_service_purchase';out.mkdir(exist_ok=True)
    np.savez_compressed(out/'aligned.npz',ids=ids,y=y,**saved)
    (ROOT/'reports/nov23_matched_learning_curve/continuing_service_purchase.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
