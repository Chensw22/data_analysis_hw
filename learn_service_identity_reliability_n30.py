"""Learn when to trust identified service amounts by calibrating alternative outcome models on separate orders."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count
from audit_remaining_mixed_receipt_votes_n30 import populations
from four_tied_releases_n30 import data
from integrate_service_assignments_n30 import OUT as ASSIGN,design,fit as experts

OUT=ART/'nov30_learn_service_identity_reliability'
REPORT=ROOT/'reports/nov23_matched_learning_curve/learn_service_identity_reliability_n30.json'


def gate_features(f,amounts):
    sorted_values=np.sort(amounts[:,:2],axis=1)
    personal=np.sort(amounts[:,2:],axis=1)
    planet=pd.get_dummies(f.HomePlanet.astype('string').fillna('?'),dtype=float)
    return np.c_[planet,f.Age.fillna(28)/40,f.PassengerId.str[:4].map(f.PassengerId.str[:4].value_counts()),
                 (sorted_values[:,1]-sorted_values[:,0])/6,(personal[:,2]-personal[:,1])/6,
                 (sorted_values[:,-1]-personal[:,-1])/5,(amounts>0).sum(1),np.min(amounts,axis=1)<0]


def mixture(x,p,y,c):
    # Fit reliability on unbiased calibration rows; identical experts have zero influence
    # on the fitted feature slopes for that person.
    features=x.shape[1]
    experts=p.shape[1]
    def loss(flat):
        w=flat.reshape(features,experts)
        mix=softmax(x[:c]@w,axis=1)
        start=p[:c]
        estimate=(mix*start).sum(1).clip(.00001,.99999)
        value=-np.log(np.where(y,estimate,1-estimate)).sum()
        outward=(estimate-y)/(estimate*(1-estimate))
        gradient=x[:c].T@((outward[:,None]*mix)*(start-estimate[:,None]))
        return value+2*np.sum(w*w),(gradient+4*w).ravel()
    solution=minimize(loss,np.zeros(features*experts),jac=True,method='L-BFGS-B',options={'maxiter':220})
    if not solution.success:raise RuntimeError(solution.message)
    w=softmax(x[c:]@solution.x.reshape(features,experts),axis=1)
    return (p[c:]*w).sum(1)


def fit(context,actual,orbit,match,features,y,g,t,q):
    estimates=[]
    for a,c in GroupKFold(3,shuffle=True,random_state=39547).split(t,groups=g[t]):
        grow,cal=t[a],t[c]
        assert not np.isin(g[grow],g[np.r_[cal,q]]).any() and not np.isin(g[cal],g[q]).any()
        ix=np.r_[cal,q]
        preds=experts(context,actual,orbit,match,y,g,grow,ix)
        # Use the learned conditional expectations for integration; uniform assignment is a diagnostic only.
        bank=preds[:,[0,2,3,4,5]]
        quality=np.c_[bank[:,0]-bank[:,1],bank[:,2]-bank[:,3],bank[:,1]-bank[:,4],bank.std(1)]
        x=np.c_[quality,features[ix]]
        dev=x[:len(cal)]
        x=((x-dev.mean(0))/dev.std(0).clip(.08)).clip(-5,5)
        xi=np.c_[np.ones(len(ix)),x]
        constant=mixture(xi[:,:1],bank,y[cal],len(cal))
        adaptive=mixture(xi,bank,y[cal],len(cal))
        estimates.append(np.c_[bank[len(cal):,0],bank[len(cal):,1],bank[len(cal):,-1],constant,adaptive])
    return np.stack(estimates,axis=1)


def run():
    f,y,_,ids,folds,conf,base,masks,solo,same=data()
    n=len(y);g=f.PassengerId.str[:4].to_numpy();idx=pd.Index(ids)
    x,actual,orbit,match,mixed=design(f)
    aux=gate_features(f,actual)
    scope,prev=populations(f,y,ids,folds,conf,base,solo,same)
    remain=scope&~prev.any(1)
    b=base['random'];region=mixed&~b&same['random']&same['ordered']&(b==base['ordered'])
    OUT.mkdir(exist_ok=True);flags={};report={}
    for tag in [*folds,'extra']:
        scores=np.full((len(ids),3,5),np.nan)
        for k in range(8):
            with np.load(ASSIGN/f'{tag}_{k}.npz') as z:
                t=z['t'];q=idx.get_indexer(z['ids'])
                np.testing.assert_array_equal(z['labels'],y[t])
            assert (q>=0).all() and not np.isin(g[t],g[q]).any()
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                values=fit(x,actual,orbit,match,aux,y,g,t,q)
                np.savez_compressed(path,t=t,labels=y[t],ids=ids[q],scores=values)
            with np.load(path) as z:
                for key,v in [('ids',ids[q]),('t',t),('labels',y[t])]:np.testing.assert_array_equal(z[key],v)
                scores[q]=z['scores']
        assert np.isfinite(scores[mixed]).all()
        original,weighted,anon,constant,chosen=scores.mean(1).T
        candidates=dict(adaptive=chosen>.5,constant=constant>.5,
             learns_reversal=(chosen>.5)&(original<=.5),
             needs_context=(chosen>.5)&(constant<=.5)&(original<=.5),
             unanimous=(scores[:,:,4]>.5).all(1),anonymity_supported=(chosen>.5)&(anon>.5)&(original<=.5))
        flags[tag]={k:v&region for k,v in candidates.items()}
    bank=list(flags.values())
    flags['majority']={k:np.stack([v[k] for v in bank]).sum(0)>=2 for k in bank[0]}
    for tag,items in flags.items():
        rows={}
        for k,v in items.items():
            rows[k]={zone:count(v[:n],mask,y!=b[:n]) for zone,mask in dict(all=masks['random']['all'],
                fresh=masks['random']['new_orders'],mixed199=scope,mixed178=remain).items()}
            rows[k]['test']=int(v[n:].sum())
        report[tag]=rows
        print(tag,[(k,v['all'],v['mixed178'],v['test']) for k,v in rows.items()],flush=True)
    report['method']='In each outer training set use three training/calibration rotations by order. Predict outcomes on untouched calibration bookings with actual service identities, conditionally averaged identities for either or both families, and a separate anonymous model. Learn convex mixture weights on those calibration outcomes, conditional on disagreements, amount gaps, party size and registration. Compare constant weights and the original predictor. No label from the held query enters either training stage.'
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
