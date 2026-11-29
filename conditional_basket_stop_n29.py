"""Evaluate stopping after one or two known purchases, conditional on those observed purchases."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,FEES,count,data,tree
from paired_view_interactions_n28 import matrices


def layouts(frame,depth):
    fees=frame[FEES].to_numpy();complete=np.isfinite(fees).all(1)
    order=np.argsort(-np.nan_to_num(fees),axis=1,kind='stable')
    charges=np.take_along_axis(fees,order,axis=1)
    active=(fees>0).sum(1)
    eligible=complete&(active>=depth)
    ties=(charges[:,depth-1]==charges[:,depth])&(charges[:,depth]>0)
    eligible&=~ties
    core=np.zeros(fees.shape,bool);np.put_along_axis(core,order[:,:depth],True,axis=1)
    reg,_,berth,party=matrices(frame)
    x=np.c_[reg,berth,party[:,:2],core,np.where(core,np.log1p(np.nan_to_num(fees)),0)]
    remainder=(fees>0)&~core
    return x,remainder,core,eligible,active==depth


def score(x,others,core,y,t,q):
    initial=tree().fit(x[t],y[t]).predict(x[q],raw_score=True)
    absent=~others.any(1)
    def likelihood(t,outcome):
        model=tree().fit(np.c_[x[t],y[t]],outcome[t])
        return [np.log(model.predict_proba(np.c_[x[q],np.full(len(q),hyp)])[:,1].clip(.003,.997)) for hyp in [0,1]]
    no,yes=likelihood(t,absent);joint=yes-no
    independent=np.zeros(len(q))
    for j in range(5):
        no,yes=likelihood(t[~core[t,j]],~others[:,j])
        independent+=np.where(core[q,j],0,yes-no)
    return np.column_stack([initial,initial+independent,initial+joint])


def run():
    frame,y,g,ids,folds,conf,base,masks,solo=data();n=len(y);saved={};report={k:{} for k in folds}
    for depth in [1,2]:
        x,others,core,eligible,stop=layouts(frame,depth)
        scope=eligible&stop
        for tag,fold in folds.items():
            key=tag+str(depth);scores=np.zeros((len(frame),3))
            for k in range(9):
                t=np.flatnonzero(eligible[:n]&(fold!=k));q=np.flatnonzero(scope[:n]&(fold==k)) if k<8 else n+np.flatnonzero(scope[n:])
                if k==8 and tag=='ordered':scores[q]=saved['random'+str(depth)][q];continue
                assert not np.isin(g[t],frame.PassengerId.iloc[q].str[:4]).any()
                scores[q]=score(x,others,core,y,t,q)
            b=base[tag];margin=np.where(b,1.,-1.)*conf
            prior,ind,joint=scores.T
            flag=scope&((joint>=0)!=b)&((margin+joint-ind>=0)!=b)
            for label,action in [('increment',flag),('core_confirmed',flag&((prior>=0)!=b))]:
                r={s:count(action[:n],m,b[:n]!=y) for s,m in masks[tag].items()};r['test']=int(action[n:].sum())
                report[tag][str(depth)+'_'+label]=r
            saved[key]=scores;print(key,report[tag][str(depth)+'_increment'],flush=True)
        saved['scope'+str(depth)]=scope
    out=ART/'nov29_conditional_basket_stop';out.mkdir(exist_ok=True)
    np.savez_compressed(out/'aligned.npz',ids=ids,y=y,**saved)
    (ROOT/'reports/nov23_matched_learning_curve/conditional_basket_stop.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
