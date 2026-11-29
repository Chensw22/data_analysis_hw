"""Separate the information in two service families' marginal frequencies from their co-occurrence."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, FEES, count, data, tree
from paired_view_interactions_n28 import matrices


def design(frame):
    reg,_,berth,party=matrices(frame)
    fees=frame[FEES].to_numpy()
    retail=np.any(fees[:,[1,2]]>0,axis=1)
    personal=np.any(fees[:,[0,3,4]]>0,axis=1)
    # Model the observed billing record, including the five missingness indicators.
    return np.c_[reg,berth,party[:,:2],~np.isfinite(fees)],2*retail.astype(int)+personal


def score(x,cell,y,t,q):
    prior=tree().fit(x[t],y[t]).predict(x[q],raw_score=True)
    model=tree().fit(np.c_[x[t],y[t]],cell[t])
    np.testing.assert_array_equal(model.classes_,np.arange(4))
    ll=[]
    for label in [False,True]:
        prob=model.predict_proba(np.c_[x[q],np.full(len(q),label)]).reshape(-1,2,2)
        a,b=np.divmod(cell[q],2)
        rows=np.arange(len(q))
        # Both approximations use exactly the same fitted marginal probabilities.
        independent=prob.sum(2)[rows,a]*prob.sum(1)[rows,b]
        joint=prob[rows,a,b]
        ll.append(np.log(np.c_[independent,joint].clip(1e-9)))
    return np.column_stack([prior,prior[:,None]+ll[1]-ll[0]])


def policies(values,parent,confidence):
    prior,independent,joint=values.T
    margin=np.where(parent,1.,-1.)*confidence
    increment=((joint>=0)!=parent) & ((margin+joint-independent>=0)!=parent)
    return dict(joint_increment=increment,prior_confirmed=increment & ((prior>=0)!=parent))


def run():
    frame,y,g,ids,folds,confidence,base,masks,solo=data()
    n=len(y)
    x,cell=design(frame)
    groups=frame.PassengerId.str[:4].to_numpy()
    report,cache={},{}
    for tag,fold in folds.items():
        raw=np.zeros((len(frame),3))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(frame))
            assert not np.isin(groups[t],groups[q]).any()
            if k==8 and tag=='ordered':
                raw[q]=cache['random'][q]
            else:
                raw[q]=score(x,cell,y,t,q)
        b=base[tag]
        result={}
        for name,change in policies(raw,b,confidence).items():
            row={}
            for c,mask in [('all',np.ones(len(frame),bool)),('no_reported_spend',cell==0),
                           ('personal_only',cell==1),('retail_only',cell==2),('both',cell==3),('some_spend',cell!=0)]:
                fl=change&mask
                row[c]={s:count(fl[:n],pop,b[:n]!=y) for s,pop in masks[tag].items()}
                row[c]['test']=int(fl[n:].sum())
            result[name]=row
        report[tag]=result
        cache[tag]=raw
        print(tag, [(k,v['all'],v['test']) for k,v in result['joint_increment'].items()],flush=True)
    out=ART/'nov29_coupled_service_families'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'aligned.npz',ids=ids,y=y,cell=cell,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/coupled_service_families.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
