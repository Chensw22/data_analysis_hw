"""Calibrate the shared change of two boosting architectures on separate held bookings."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from five_scored_releases_d01 import load
from locate_unresolved_after_pair_training_d01 import OUT as PREVIOUS
from replicate_hard_weights_on_catboost_d01 import OUT as INPUT, TAGS

OUT=ART/'dec01_assess_weighted_cross_architecture'
REPORT=ROOT/'reports/nov23_matched_learning_curve/assess_weighted_cross_architecture_agreement_d01.json'


def fit(x,t,q,wrong):
    scaler=StandardScaler().fit(x[t])
    model=LogisticRegression(C=.16,max_iter=400).fit(scaler.transform(x[t]).clip(-6,6),wrong[t])
    return model.predict_proba(scaler.transform(x[q]).clip(-6,6))[:,1]


def run():
    ids,y,parent,known,later,_,_=load()
    n=len(y)
    with np.load(PREVIOUS/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        area=a['new']
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        margin=a['conf']
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/nm) for nm in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId,ids)
    group=f.PassengerId.str[:4].to_numpy()
    paid=f[FEES].gt(0).to_numpy()
    r,p=paid[:,[1,2]].any(1),paid[:,[0,3,4]].any(1)
    wrong=parent[:n]!=y
    early=np.r_[known&~later,np.zeros(len(ids)-n,bool)]
    sign=np.where(parent,-1,1)
    regions=dict(all=np.ones(len(ids),bool),remaining=area,zero=area&~r&~p&parent,mixed=area&r&p&~parent)
    def stats(v):
        return {key:dict(**count(v[:n],known&m[:n],wrong),later=count(v[:n],later&m[:n],wrong),
                    test=int((v[n:]&m[n:]).sum())) for key,m in regions.items()}
    report={}
    series=[]
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        with np.load(INPUT/f'{tag}.npz') as a:
            np.testing.assert_array_equal(ids,a['ids'])
            np.testing.assert_array_equal(y,a['y'])
            fold=a['fold']
            leaf=a['leaf']*sign[:,None]
            cat=a['scores']*sign[:,None]
        base=np.c_[margin.clip(0,7),np.log1p(margin),parent,r,p,leaf[:,0],cat[:,0],np.minimum(leaf[:,0],cat[:,0])]
        movement=np.c_[leaf[:,1]-leaf[:,0],cat[:,1]-cat[:,0]]
        placebo=np.c_[movement[:,0],cat[:,2]-cat[:,0]]
        def extend(shift):
            same=np.minimum(shift[:,0],shift[:,1])
            return np.c_[base,shift,same,same*np.log1p(margin),shift*base[:,5:7],np.min(base[:,5:7]+shift,axis=1)]
        risks=np.empty((len(ids),3))
        cal=allocation(group,tag+'other-held-orders',3)
        for i in range(5):
            for j in range(3):
                t=np.flatnonzero((fold==i)&(cal!=j)&early)
                q=np.flatnonzero((fold==i)&(cal==j))
                assert not np.isin(group[t],group[q]).any()
                for k,x in enumerate((base,extend(movement),extend(placebo))):
                    risks[q,k]=fit(x,t,q,wrong)
        base_risk,real,sham=(risks>.5).T
        both=(leaf[:,1]>0)&(cat[:,1]>0)
        increment=both&((leaf[:,0]<=0)|(cat[:,0]<=0))
        rules=dict(calibrated=both&real,weighted_addition=both&real&~base_risk,only_real=both&real&~base_risk&~sham,
                   qualified_increment=increment&real,increment_specific=increment&real&~sham,
                   independent_raw_confirm=increment&(cat[:,2]<=0)&real)
        series.append(rules)
        report[tag]={k:stats(v) for k,v in rules.items()}
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,risks=risks,**rules)
    repeated={z:stats(np.stack([p[z] for p in series]).sum(0)>=2) for z in series[0]}
    REPORT.write_text(json.dumps(dict(partitions=report,repeated=repeated,
        method='Both raw models share identical outer splits and cross-fitted importance weights. '
               'Compare error calibration with ordinary logits versus true movement versus shuffled-weight '
               'CatBoost movement. Calibrator trains only on other early bookings within the shared holdout. '
               'Parent confidence is a historical proxy. Repeated rule needs two of three outer splits.'),indent=2)+'\n')
    print(repeated,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
