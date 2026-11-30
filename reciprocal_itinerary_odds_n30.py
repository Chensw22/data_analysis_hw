"""Check a route's outcome evidence in both directions, reconciling two conditional probability tables."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count,tree
from audit_remaining_mixed_receipt_votes_n30 import populations
from audit_shared_failure_directions_n29 import test_consensus
from four_tied_releases_n30 import data
from joint_split_search_n30 import OUT as SEARCH
from paired_view_interactions_n28 import matrices
from route_consensus_age_receipt_n30 import membership

OUT=ART/'nov30_reciprocal_itinerary_odds'
REPORT=ROOT/'reports/nov23_matched_learning_curve/reciprocal_itinerary_odds_n30.json'
SEED=39461


def design(f):
    _,bill,berth,party=matrices(f)
    state=pd.get_dummies(f[['CryoSleep','VIP']].astype('string').fillna('?'),dtype=float)
    x=np.c_[state,f.Age.fillna(-1),bill,berth,party]
    return x,pd.factorize(f.HomePlanet,sort=True)[0],pd.factorize(f.Destination,sort=True)[0]


def transition(x,start,end,y,t,q):
    idx=t[(start[t]>=0)&(end[t]>=0)]
    choices=int(start.max()+1)
    grow=np.c_[x[idx],np.eye(choices)[start[idx]],y[idx]]
    clf=tree().set_params(n_estimators=95,num_leaves=9,min_child_samples=52,n_jobs=1).fit(grow,end[idx])
    np.testing.assert_array_equal(clf.classes_,np.arange(end.max()+1))
    tables=[]
    for cl in (False,True):
        rows=np.repeat(q,choices)
        indicators=np.tile(np.eye(choices),(len(q),1))
        v=clf.predict_proba(np.c_[x[rows],indicators,np.full(len(rows),cl)]).reshape(len(q),choices,-1)
        v=.99*v+.01/v.shape[2]
        tables.append(v)
    return np.stack(tables)


def reconcile(forward,backward):
    # Start at stationarity of the alternating origin/destination sampler. Use the
    # average of its two adjacent joint tables, which have the same marginal masses.
    step=forward@backward
    # Solve the finite-state stationarity equations plus normalization for each passenger.
    size=step.shape[-1]
    matrix=step.swapaxes(-1,-2)-np.eye(size)
    matrix[...,-1,:]=1.
    rhs=np.zeros((*step.shape[:-1],1));rhs[...,-1,0]=1.
    p=np.linalg.solve(matrix,rhs)
    destination=(p.swapaxes(-1,-2)@forward)
    a=p*forward
    b=backward.swapaxes(-1,-2)*destination
    np.testing.assert_allclose(a.sum(-1),b.sum(-1),atol=1.e-9)
    np.testing.assert_allclose(a.sum(-2),b.sum(-2),atol=1.e-9)
    return (a+b)/2


def fit(x,origin,destination,y,g,t,q):
    assert not np.isin(g[t],g[q]).any()
    valid=(origin[q]>=0)&(destination[q]>=0)
    i=np.flatnonzero(valid)
    a=transition(x,origin,destination,y,t,q)
    rev=transition(x,destination,origin,y,t,q)
    j=reconcile(a,rev)
    u=origin[q[i]];v=destination[q[i]]
    joint=j[:,i,u,v]
    dep=joint/(j.sum(-1)[:,i,u]*j.sum(-2)[:,i,v])
    def lr(prob):
        return np.log(prob[1]/prob[0])
    scores=np.zeros((len(q),4))
    scores[i]=np.column_stack([lr(a[:,i,u,v]),lr(rev[:,i,v,u]),lr(joint),lr(dep)])
    return scores


def rules(raw,b,conf):
    a,r,j,d=(raw*np.where(b,-1.,1.)[:,None]).T
    return dict(forward=a>conf,reverse=r>conf,joint=j>conf,
                both_directions=np.minimum(a,r)>conf,
                reciprocal_joint=(j>conf)&(a>0)&(r>0),
                dependency=(d>conf)&(a>0)&(r>0),
                forward_confirmed_by_reverse=(a>conf)&(r>0))


def run():
    f,y,_,ids,folds,conf,base,masks,solo,same=data()
    n=len(y);g=f.PassengerId.str[:4].to_numpy()
    x,o,d=design(f)
    known=(o>=0)&(d>=0)
    b=base['random'];index=pd.Index(ids)
    hist=np.r_[masks['random']['hard']&masks['ordered']['hard'],test_consensus(f,y,ids)]
    active=known&hist&same['random']&same['ordered']&(b==base['ordered'])
    original,seen=populations(f,y,ids,folds,conf,base,solo,same)
    uncovered=original&~seen.any(1)
    fold3=np.full(n,-1,int)
    for k,(_,h) in enumerate(GroupKFold(8,shuffle=True,random_state=SEED).split(g[:n],groups=g[:n])):fold3[h]=k
    tcode=membership(g[n:],str(SEED),g[:n],fold3)
    OUT.mkdir(exist_ok=True);plans={};result={}
    for tag,fold in dict(**folds,extra=fold3).items():
        raw=np.full((len(f),4),np.nan)
        for k in range(8):
            t=np.flatnonzero(fold!=k)
            if tag in folds:
                with np.load(SEARCH/f'{tag}_{k}.npz') as z:q=index.get_indexer(z['ids'])
            else:q=np.r_[np.flatnonzero(fold==k),n+np.flatnonzero(tcode==k)]
            assert (q>=0).all()
            np.testing.assert_array_equal(q[q<n],np.flatnonzero(fold==k))
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                scores=fit(x,o,d,y,g,t,q)
                np.savez_compressed(path,t=t,labels=y[t],ids=ids[q],scores=scores)
            with np.load(path) as z:
                for key,v in [('ids',ids[q]),('t',t),('labels',y[t])]:np.testing.assert_array_equal(z[key],v)
                raw[q]=z['scores']
        assert np.isfinite(raw).all()
        plans[tag]={k:v&active for k,v in rules(raw,b,conf).items()}
    bank=list(plans.values())
    plans['majority']={k:np.stack([row[k] for row in bank]).sum(0)>=2 for k in bank[0]}
    for tag,items in plans.items():
        table={}
        for k,v in items.items():
            table[k]={zone:count(v[:n],select,b[:n]!=y) for zone,select in dict(all=masks['random']['all'],
                      fresh=masks['random']['new_orders'],mixed199=original,mixed178=uncovered).items()}
            table[k]['test']=int(v[n:].sum())
        result[tag]=table
        print(tag,[(k,v['all'],v['mixed178'],v['test']) for k,v in table.items()],flush=True)
    result['method']='For each assumed transport outcome estimate destination conditional on origin and the reciprocal origin conditional on destination. Reconcile the two transitions via their stationary distributions. Compare the observed route likelihood, marginal-adjusted association, and the two conditional likelihoods. All models condition on spending, demographics and cabin; neither location is included in the common covariates. Three distinct train and test fits per route; reference restricted to four-way agreement and historical consensus.'
    REPORT.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
