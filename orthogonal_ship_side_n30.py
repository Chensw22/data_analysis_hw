"""Estimate variation in ship-side associations after removing measured covariate imbalance."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count,tree
from crossfit_pairwise_manifest_evidence_n30 import OUT as FOLDS
from paired_view_interactions_n28 import matrices
from tabicl_pair_evidence_n30 import OUT as ARCHIVE,TAGS

OUT=ART/'nov30_orthogonal_ship_side'
REPORT=ROOT/'reports/nov23_matched_learning_curve/orthogonal_ship_side_n30.json'


def fit(x,a,g,y,t,q):
    assert not np.isin(g[t],g[q]).any()
    oof=np.empty((len(t),2));test=[]
    for grow,hold in GroupKFold(3,shuffle=True,random_state=38299).split(t,groups=g[t]):
        s=t[grow];query=np.r_[t[hold],q]
        assert not np.isin(g[s],g[query]).any()
        risks=[]
        for outcome in (y,a):
            reg=tree().fit(x[s],outcome[s])
            risks.append(reg.predict_proba(x[query])[:,1])
        pr=np.column_stack(risks)
        oof[hold]=pr[:len(hold)];test.append(pr[len(hold):])
    expectation,propensity=oof.T
    m,p=np.mean(test,axis=0).T
    residue=a[t].astype(float)-propensity.clip(.03,.97)
    target=(y[t]-expectation)/residue
    weight=residue**2
    average=np.average(target,weights=weight)
    # The expected squared-error gradient is insensitive at first order to small
    # errors in the two nuisance functions. This is a predictive association.
    model=lgb.LGBMRegressor(n_estimators=100,num_leaves=7,min_child_samples=70,learning_rate=.04,
                             reg_lambda=8,n_jobs=2,verbosity=-1,force_col_wise=True)
    model.fit(x[t],target,sample_weight=4*weight)
    tau=model.predict(x[q])
    direct=tree().fit(np.c_[x[t],a[t]],y[t]).predict_proba(np.c_[x[q],a[q]])[:,1]
    displacement=a[q].astype(float)-p.clip(.03,.97)
    return logit(np.column_stack([m,direct,m+displacement*average,m+displacement*tau]).clip(.003,.997))


def run():
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    with np.load(ARCHIVE/'reference.npz') as z:
        ids=z['ids'];y=z['y'];b=z['incumbent'];elig=z['eligible'];conf=z['conf']
        comparable=z['all'];later=z['later']
    n=len(y);g=f.PassengerId.str[:4].to_numpy();idx=pd.Index(ids)
    np.testing.assert_array_equal(ids,f.PassengerId.to_numpy(str))
    with np.load(ART/'nov30_broad_repair_frontier/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        scope=z['scope'];hard=scope&~z['any']
    cabin=f.Cabin.str.split('/',expand=True);known=cabin[2].notna().to_numpy();star=cabin[2].eq('S').to_numpy()
    reg,bills,_,party=matrices(f);deck=pd.get_dummies(cabin[0],dtype=float)
    x=np.c_[reg,bills,party,deck,g.astype(float)/10000]
    earth=f.HomePlanet.eq('Earth').to_numpy()
    free=~f[FEES].gt(0).any(axis=1).to_numpy()
    earthfree=earth&free;wrong=b[:n]!=y
    assert int((earthfree[:n]&b[:n]&hard[:n]&wrong).sum())==220
    groups=dict(all=np.ones(len(ids),bool), earth_zero=earthfree,earth_zero_persistent=earthfree&scope,
                persistent=scope)
    roster={}
    for place,mask in dict(earth=earth,europa=f.HomePlanet.eq('Europa').to_numpy(),
                           mars=f.HomePlanet.eq('Mars').to_numpy(),missing=f.HomePlanet.isna().to_numpy()).items():
        region=hard&free&b&mask
        roster[place]=dict(train=int(region[:n].sum()),errors=int((region[:n]&wrong).sum()),test=int(region[n:].sum()))
    OUT.mkdir(exist_ok=True);votes={}
    for tag in TAGS:
        raw=np.zeros((len(ids),4));seen=np.zeros(len(ids),bool)
        for k in range(8):
            with np.load(FOLDS/f'{tag}_{k}.npz') as z:
                t=z['t'];q=idx.get_indexer(z['ids'])
                np.testing.assert_array_equal(z['labels'],y[t])
            t=t[known[t]];q=q[known[q]];assert not seen[q].any()
            raw[q]=fit(x,star,g,y,t,q);seen[q]=True
        np.testing.assert_array_equal(seen,known)
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=raw,known=known)
        raw_score,direct,constant,varied=(raw*np.where(b,-1.,1.)[:,None]).T
        plans=dict(varied=varied>0,uniform=constant>0,relative=(varied-constant>conf)&(varied>0),
                   vary_only=(varied>0)&(constant<=0),confirmed=(direct>0)&(varied>0),
                   reversed=(direct<=0)&(varied>0)&(varied>constant),
                   over_unadjusted=(varied>0)&(raw_score<=0)&(varied-raw_score>conf))
        votes[tag]={k:v&elig&known for k,v in plans.items()}
    banks=list(votes.values());votes['majority']={k:np.stack([row[k] for row in banks]).sum(0)>=2 for k in banks[0]}
    def stats(flag,m):
        flag=flag&m
        return dict(all=count(flag[:n],comparable,wrong),later=count(flag[:n],later,wrong),
                    hard=count(flag[:n],hard[:n],wrong),test=int(flag[n:].sum()))
    report={tag:{k:{d:stats(v,m) for d,m in groups.items()} for k,v in plans.items()} for tag,plans in votes.items()}
    report.update(no_positive_false_positives=roster,method='Predict observed side and transport from same pre-side fields on '
                  'disjoint bookings. Use within-order-out residuals and squared assignment residual weights to estimate how '
                  'port/starboard association varies with route, occupant and spending. A constant association and direct '
                  'classification using side are controls. This does not identify an intervention effect.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print({k:v['earth_zero'] for k,v in report['majority'].items()},flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
