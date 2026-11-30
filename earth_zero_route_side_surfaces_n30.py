"""Estimate age and cabin-position risk curves for zero-charge Earth passengers on each route and side."""
import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix,hstack
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count
from crossfit_pairwise_manifest_evidence_n30 import OUT as FOLDS
from tabicl_pair_evidence_n30 import OUT as ARCHIVE,TAGS

OUT=ART/'nov30_earth_zero_route_side_surfaces'
REPORT=ROOT/'reports/nov23_matched_learning_curve/earth_zero_route_side_surfaces_n30.json'


def linear_basis(x,knots):
    # Continuous, piecewise-linear hat functions; missing values have a separate indicator.
    grid=np.asarray(knots,dtype=float);ok=np.isfinite(x)
    z=np.where(ok,x,grid[0]).clip(grid[0],grid[-1])
    j=np.searchsorted(grid[1:-1],z);fraction=(z-grid[j])/(grid[j+1]-grid[j])
    basis=np.zeros((len(x),len(grid)+1))
    rows=np.flatnonzero(ok)
    basis[rows,j[ok]]=1-fraction[ok];basis[rows,j[ok]+1]=fraction[ok]
    basis[~ok,-1]=1
    np.testing.assert_allclose(basis.sum(1),1)
    return basis


def product(x,y):
    return (x[:,:,None]*y[:,None,:]).reshape(len(x),-1)


def designs(f):
    cabin=f.Cabin.str.split('/',expand=True);lane=cabin[0]+cabin[2];num=pd.to_numeric(cabin[1])
    pos=((num+.5)/(num.groupby(lane).transform('max')+1)).to_numpy()
    group=f.PassengerId.str[:4];size=group.map(group.value_counts())
    def cats(s):
        return pd.get_dummies(s.astype('string').fillna('?'),dtype=float).to_numpy()
    age=linear_basis(f.Age.to_numpy(),[0,7,13,17,22,30,45,65,80])
    space=linear_basis(pos,np.linspace(0,1,7))
    route=cats(f.Destination);side=cats(cabin[2]);sleep=cats(f.CryoSleep)
    ticket=product(route,side);deck=cats(cabin[0]);party=cats(size.clip(upper=5))
    main=csr_matrix(np.c_[route,side,sleep,deck,party,age,cats(f.VIP),f[FEES].isna().to_numpy(),
                    product(sleep,age),product(route,age),product(sleep,route),ticket,
                    product(side,sleep),product(deck,side),product(party,age)])
    # Same age/longitudinal basis and fixed knots in every arm.
    spatial=csr_matrix(np.c_[space,product(space,age),product(deck,space),product(side,space),product(route,space)])
    separate=csr_matrix(np.c_[product(ticket,age),product(ticket,space),product(product(ticket,space),age),
                              product(ticket,sleep),product(product(ticket,sleep),age)])
    return [main,hstack([main,spatial],format='csr'),hstack([main,spatial,separate],format='csr')]


def fit(x,y,g,t,q):
    assert not np.isin(g[t],g[q]).any()
    regularization=(.15,1.,6.)
    scores=np.zeros((len(regularization),))
    for a,c in GroupKFold(3,shuffle=True,random_state=16019).split(t,groups=g[t]):
        train=t[a];valid=t[c]
        for j,value in enumerate(regularization):
            model=LogisticRegression(C=value,solver='liblinear',max_iter=200)
            s=model.fit(x[train],y[train]).decision_function(x[valid])
            scores[j]+=np.sum(np.logaddexp(0,s)-y[valid]*s)
    value=regularization[int(np.argmin(scores))]
    model=LogisticRegression(C=value,solver='liblinear',max_iter=200)
    return model.fit(x[t],y[t]).decision_function(x[q]),value


def run():
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    with np.load(ARCHIVE/'reference.npz') as z:
        ids=z['ids'];y=z['y'];b=z['incumbent'];elig=z['eligible'];conf=z['conf'];known=z['all'];later=z['later']
    np.testing.assert_array_equal(f.PassengerId.to_numpy(str),ids)
    n=len(y);g=f.PassengerId.str[:4].to_numpy();idx=pd.Index(ids)
    pop=f.HomePlanet.eq('Earth').to_numpy()&~f[FEES].gt(0).any(axis=1).to_numpy()
    with np.load(ART/'nov30_broad_repair_frontier/aligned.npz') as z:
        np.testing.assert_array_equal(ids,z['ids']);scope=z['scope'];hard=scope&~z['any']
    arms=designs(f);votes={};metric={};OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        raw=np.full((len(ids),3),np.nan);settings=[]
        for k in range(8):
            with np.load(FOLDS/f'{tag}_{k}.npz') as z:
                t=z['t'];q=idx.get_indexer(z['ids'])
                np.testing.assert_array_equal(z['labels'],y[t])
            t=t[pop[t]];q=q[pop[q]]
            params=[]
            for j,x in enumerate(arms):
                raw[q,j],value=fit(x,y,g,t,q);params.append(value)
            settings.append(params)
        assert np.isfinite(raw[pop]).all() and np.isnan(raw[~pop]).all()
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=raw,parameters=settings,pop=pop)
        baseline,shared,separate=(raw*np.where(b,-1.,1.)[:,None]).T
        rules=dict(unlocated=baseline>0,shared=shared>0,route_specific=separate>0,
                   shared_and_specific=(shared>0)&(separate>0),new_route=(separate>0)&(shared<=0),
                   confirm_new_location=(shared>0)&(separate>0)&(baseline<=0),
                   exceeds_margin=(separate>0)&(separate-np.maximum(baseline,shared)>conf))
        votes[tag]={k:elig&pop&v for k,v in rules.items()}
        metric[tag]=((raw[:n][pop[:n]]>=0)==y[pop[:n],None]).mean(0).tolist()
    banks=list(votes.values())
    votes['majority']={k:np.stack([v[k] for v in banks]).sum(0)>=2 for k in banks[0]}
    def measure(v):
        wrong=y!=b[:n]
        return dict(all=count(v[:n],known,wrong),later=count(v[:n],later,wrong),hard=count(v[:n],hard[:n],wrong),
                    previous_positive=count(v[:n],hard[:n]&b[:n],wrong),test=int(v[n:].sum()),
                    hardest_test=int((v[n:]&hard[n:]).sum()))
    result={tag:{k:measure(v) for k,v in rule.items()} for tag,rule in votes.items()}
    result.update(accuracy_over_all_earth_zero=metric,method='Train only on Earth passengers without any recorded positive '
                  'charge. Select regularization by independent inner order folds for three nested logistic spline models: '
                  'demographics and route, shared cabin-coordinate curves, and side/route-specific coordinate and age surfaces. '
                  'All rows, including missing cabin, sleep or destination, receive predictions.')
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    print(metric,result['majority'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
