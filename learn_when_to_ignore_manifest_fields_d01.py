"""Train a conditional mixture over full and ablated feature views, without the incumbent in training."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,softmax
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,FEES,count
from blind_neural_kernel_benchmark_d01 import allocation
from decompose_manifest_view_errors_d01 import OUT as ORIGINAL
from five_scored_releases_d01 import load
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices

OUT=ART/'dec01_learn_when_to_ignore_manifest_fields'
REPORT=ROOT/'reports/nov23_matched_learning_curve/learn_when_to_ignore_manifest_fields_d01.json'
MASKS=(15,14,13,11,7)


def mixture(train_p,train_x,y,query_p,query_x):
    width=train_x.shape[1]
    models=train_p.shape[1]
    # Default to the full model, with symmetric prior weight for each ablation.
    offset=np.r_[np.log(4.),np.zeros(models-1)]
    def weights(x,v):
        return softmax(offset+np.c_[np.zeros(len(x)),x @ v.reshape(width,models-1)],axis=1)
    def objective(v):
        w=weights(train_x,v)
        p=np.clip((train_p*w).sum(1),1.e-9,1-1.e-9)
        lp=np.log(np.where(y,p,1-p))
        multiplier=(p-y)/(p*(1-p))
        grad=train_x.T @ (multiplier[:,None]*w[:,1:]*(train_p[:,1:]-p[:,None]))
        return -lp.sum()+4*np.dot(v,v),grad.ravel()+8*v
    fit=minimize(objective,np.zeros(width*(models-1)),jac=True,method='L-BFGS-B',options={'maxiter':250})
    if not fit.success:
        raise RuntimeError(fit.message)
    return (query_p*weights(query_x,fit.x)).sum(1)


def main():
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    ids=frame.PassengerId.to_numpy(str)
    y=frame.Transported.dropna().to_numpy(bool)
    n=len(y)
    g=frame.PassengerId.str[:4].to_numpy()
    views=matrices(frame)
    designs=[np.column_stack([v for j,v in enumerate(views) if mask&(1<<j)]) for mask in MASKS]
    charges=frame[FEES]
    paid=charges.gt(0).to_numpy()
    context=np.column_stack((np.ones(len(ids)),paid[:,[1,2]].any(1),paid[:,[0,3,4]].any(1),
          charges.isna().any(axis=1),charges.gt(0).sum(axis=1)/5,frame.CryoSleep.eq(True),frame.CryoSleep.isna(),
          frame.HomePlanet.eq('Earth'),frame.HomePlanet.eq('Mars'),frame.Age.lt(13),frame.Cabin.isna(),
          frame.PassengerId.str[:4].duplicated(keep=False),frame.Age.isna())).astype(float)
    with np.load(ORIGINAL/'aligned.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        np.testing.assert_array_equal(y,a['y'])
        fold=a['fold']
        held_p=expit(a['scores'][:,MASKS])
    np.testing.assert_array_equal(fold,allocation(g,'dec01-held-93719',3))
    nested=allocation(g,'dec01-expert-inner-77651',3)
    forecasts=np.full((len(ids),3),np.nan)
    for k in range(3):
        t=np.flatnonzero(fold[:n]!=k)
        q=np.flatnonzero(fold==k)
        metap=np.full((len(t),len(MASKS)),np.nan)
        for j in range(3):
            tr=t[nested[t]!=j]
            val=np.flatnonzero(nested[t]==j)
            assert not np.isin(g[tr],g[q]).any() and not np.isin(g[tr],g[t[val]]).any()
            for m,x in enumerate(designs):
                metap[val,m]=boost().fit(x[tr],y[tr]).predict_proba(x[t[val]])[:,1]
        assert np.isfinite(metap).all()
        def expand(c,p):
            return np.column_stack((c, p[:,0]-.5,p[:,1:]-p[:,:1]))
        for j,(a,b) in enumerate(((context[t,:1],context[q,:1]),(context[t],context[q]),
                                  (expand(context[t],metap),expand(context[q],held_p[q])))):
            forecasts[q,j]=mixture(metap,a,y[t],held_p[q],b)
    assert np.isfinite(forecasts).all()
    ids2,y2,parent,known,later,same,hard=load()
    np.testing.assert_array_equal(ids,ids2)
    np.testing.assert_array_equal(y,y2)
    base=held_p[:,0]>=.5
    constant,by_context,with_scores=((forecasts>=.5)!=parent[:,None]).T
    eligible=base==parent
    changes=dict(constant=eligible&constant,context=eligible&by_context,scores=eligible&with_scores,
                 conditional_only=eligible&~constant&by_context&with_scores)
    def stats(v,m):
        flag=v&m
        return dict(all=count(flag[:n],known,y!=parent[:n]),later=count(flag[:n],later,y!=parent[:n]),test=int(flag[n:].sum()))
    comparison={k:{r:stats(v,m) for r,m in dict(all=np.ones(len(ids),bool),five=same,shared=hard).items()}
                for k,v in changes.items()}
    native={label:dict(rows=int(m.sum()),correct=np.sum(np.c_[base[:n],forecasts[:n]>=.5][m]==y[m,None],axis=0).tolist())
            for label,m in [('all',np.ones(n,bool)),*[(str(i),fold[:n]==i) for i in range(3)]]}
    result=dict(native=native,transfer=comparison,
          method='For each disjoint outer booking panel fit a five-model mixture using three inner out-of-fold '
                 'prediction banks. Compare constant weights, passenger-dependent weights, and additional '
                 'expert disagreement inputs. No historical parent decisions or test outcomes enter the mixture. '
                 'Reuse the frozen full and ablated base model scores on outer queries.')
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,p=forecasts,base=base,fold=fold)
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    print(native,comparison,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
