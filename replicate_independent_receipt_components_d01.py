"""Check the apparent ICA-only and raw-field exceptions with two more whole-booking partitions."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

import independent_receipt_components_d01 as experiment
from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from paired_view_interactions_n28 import matrices
from route_consensus_age_receipt_n30 import membership

SEEDS=(142831,142867)
OUT=ART/'dec01_replicate_independent_components'
REPORT=ROOT/'reports/nov23_matched_learning_curve/replicate_independent_receipt_components_d01.json'
RULES=('unique_component','direct')


def run():
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/k) for k in ('train.csv','test.csv')],ignore_index=True)
    ids,y,b,known,later,five,nine,_=experiment.reference(f)
    n=len(y);g=f.PassengerId.str[:4].to_numpy();origin=f.HomePlanet.fillna('?').to_numpy(str)
    reg,bills,berth,party=matrices(f)
    fees=f[FEES].to_numpy();num=np.nan_to_num(fees)
    amount=np.log1p(num);paid=num.max(1)>0;face=(num>0)@(1<<np.arange(5))
    family=np.log1p(np.c_[num[:,[1,2]].sum(1),num[:,[0,3,4]].sum(1)])
    family_face=(family>0)@(1<<np.arange(2))
    x=np.c_[reg,berth,party,num>0,np.isnan(fees)]
    full=np.c_[x,bills];scope=five&nine;wrong=b[:n]!=y
    with np.load(experiment.OUT/'aligned.npz') as a:
        for k,v in [('ids',ids),('y',y),('scope',scope),('reference',b)]:
            np.testing.assert_array_equal(a[k],v)
        earlier={k:a['2_'+k] for k in RULES}
    def stats(v):
        return {z:dict(**count(v[:n],m[:n]&known,wrong),later=count(v[:n],m[:n]&later,wrong),
                             test=int((v& m)[n:].sum()))
                for z,m in dict(all=np.ones(len(ids),bool),scope=scope,paid_negative=scope&paid&~b).items()}
    OUT.mkdir(exist_ok=True)
    votes={};report={}
    for seed in SEEDS:
        fold=np.full(n,-1)
        for k,(_,h) in enumerate(GroupKFold(8,shuffle=True,random_state=seed).split(y,groups=g[:n])):fold[h]=k
        alloc=np.r_[fold,membership(g[n:],str(seed),g[:n],fold)]
        out={name:np.zeros(len(ids),bool) for name in RULES}
        for k in range(8):
            q=np.flatnonzero(alloc==k);t=np.flatnonzero(fold!=k)
            assert not np.isin(g[t],g[q]).any()
            path=OUT/f'{seed}_{k}.npz'
            if not path.exists():
                score,m,_,_=experiment.fit(x,full,amount,face,family,family_face,g,origin,y,t,q)
                np.savez_compressed(path,t=t,y=y[t],ids=ids[q],scores=score,valid=m)
            with np.load(path) as a:
                for field,v in [('t',t),('y',y[t]),('ids',ids[q])]:np.testing.assert_array_equal(a[field],v)
                rules=experiment.rules(a['scores'],a['valid'],b[q])
                for name in RULES:out[name][q]=rules[name]
        votes[seed]=out
        report[str(seed)]={k:stats(v) for k,v in out.items()}
    aligned=dict(ids=ids,y=y,reference=b,scope=scope)
    report['replicated']={}
    for k in RULES:
        support=np.stack([v[k] for v in votes.values()]).sum(0)
        for label,v in dict(extra_pair=support==2,original_plus_one=earlier[k]&(support>=1),
                            original_plus_both=earlier[k]&(support==2)).items():
            key=label+'_'+k;report['replicated'][key]=stats(v);aligned[key]=v
    np.savez_compressed(OUT/'aligned.npz',**aligned)
    REPORT.write_text(json.dumps(dict(checks=report,method='Refit the exact ICA and raw controls on two additional independent '
        'whole-booking partitions. Retain previous two-of-three changes only when both new allocations confirm the '
        'same passenger and direction; at-least-one is included for sensitivity. All assessments share training '
        'roster labels and no individual test outcomes.'),indent=2)+'\n')
    print(report['replicated'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
