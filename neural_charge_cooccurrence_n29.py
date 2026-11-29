"""Use a frozen in-context classifier to estimate four conditional service states under each outcome."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from conditional_spending_tabicl_n28 import FEES, raw13
from full_roster_booking_validation_n23 import ROOT, SEED, data as raw_data

OUT=ROOT/'artifacts/nov29_neural_charge_cooccurrence'
REPORT=ROOT/'reports/nov23_matched_learning_curve/neural_charge_cooccurrence.json'


def design(frame):
    x=raw13(frame).drop(columns=FEES)
    group=frame.PassengerId.str[:4]
    x['BookingSize']=group.map(group.value_counts()).to_numpy()
    for j,name in enumerate(FEES):
        x['Missing'+name]=frame[name].isna().to_numpy(dtype=float)
    left=frame[[FEES[1],FEES[2]]].gt(0).any(axis=1).to_numpy()
    right=frame[[FEES[0],FEES[3],FEES[4]]].gt(0).any(axis=1).to_numpy()
    return x,2*left.astype(int)+right


def generate(test_only):
    import torch
    from tabicl_routed_context_n23 import WEIGHT,DIGEST,TabICLClassifier
    assert hashlib.sha256(WEIGHT.read_bytes()).hexdigest()==DIGEST
    torch.set_num_threads(2)
    frame,y,g,random=raw_data()
    n=len(y)
    if test_only:
        frame=pd.concat([frame,pd.read_csv(ROOT/'data/raw/test.csv',usecols=frame.columns)],ignore_index=True)
    ids=frame.PassengerId.to_numpy(str)
    groups=frame.PassengerId.str[:4].to_numpy()
    ordered=np.empty(n,int)
    for k,b in enumerate(np.array_split(np.unique(g),8)):
        ordered[np.isin(g,b)]=k
    x,cell=design(frame)
    OUT.mkdir(exist_ok=True)
    jobs=[('full',random,8)] if test_only else [(mode,fold,k) for mode,fold in [('random',random),('ordered',ordered)] for k in range(8)]
    for mode,fold,k in jobs:
        t=np.flatnonzero(fold!=k)
        q=np.arange(n,len(frame)) if k==8 else np.flatnonzero(fold==k)
        assert not np.isin(g[t],groups[q]).any()
        file=OUT/f'{mode}_{k}.npz'
        if file.exists():
            with np.load(file) as z:
                for key,value in [('t',t),('q',q),('y',y[t]),('ids',ids[q]),('cell',cell[q]),('digest',DIGEST)]:
                    np.testing.assert_array_equal(z[key],value)
            continue
        def learner():
            return TabICLClassifier(n_estimators=2,model_path=WEIGHT,allow_auto_download=False,device='cpu',
                    batch_size=1,n_jobs=2,random_state=SEED+k,use_amp=False,kv_cache=False,use_fa3=False)
        prior=learner().fit(x.iloc[t],y[t]).predict_proba(x.iloc[q])[:,1]
        model=learner().fit(x.iloc[t].assign(OutcomeHypothesis=y[t].astype(float)),cell[t])
        np.testing.assert_array_equal(model.classes_,np.arange(4))
        question=pd.concat([x.iloc[q].assign(OutcomeHypothesis=float(cl)) for cl in [False,True]],ignore_index=True)
        mass=model.predict_proba(question).reshape(2,len(q),4).transpose(1,0,2)
        np.testing.assert_allclose(mass.sum(2),1.,atol=1e-5)
        assert np.isfinite(mass).all()
        np.savez_compressed(file,t=t,q=q,y=y[t],ids=ids[q],cell=cell[q],digest=DIGEST,prior=prior,mass=mass)
        print(mode,k,'finished',flush=True)


def posterior(mass,prior,cell):
    from scipy.special import logit
    rows=np.arange(len(cell))
    left,right=np.divmod(cell,2)
    prob=mass.reshape(-1,2,2,2)
    joint=prob[rows,:,left,right]
    marginal=prob.sum(3)[rows,:,left]*prob.sum(2)[rows,:,right]
    odds=lambda p:np.log(p[:,1].clip(1e-8)/p[:,0].clip(1e-8))
    start=logit(prior.clip(.001,.999))
    return np.c_[start,start+odds(marginal),start+odds(joint)]


def assess():
    from age_hazard_evidence_n29 import count
    from coupled_service_champion_n29 import data
    from coupled_service_families_n29 import policies
    from combine_charge_dependence_views_n29 import evidence
    frame,y,g,ids,folds,conf,base,masks,solo=data()
    n=len(y)
    _,cell=design(frame)
    result={}
    for mode,fold in folds.items():
        scores=np.empty((n,3))
        for k in range(8):
            t,q=np.flatnonzero(fold!=k),np.flatnonzero(fold==k)
            with np.load(OUT/f'{mode}_{k}.npz') as z:
                for key,value in [('t',t),('q',q),('y',y[t]),('ids',ids[q]),('cell',cell[q])]:
                    np.testing.assert_array_equal(z[key],value)
                scores[q]=posterior(z['mass'],z['prior'],z['cell'])
        b=base[mode][:n]
        rows={}
        for key,flag in policies(scores,b,conf[:n]).items():
            row={s:count(flag,pop,b!=y) for s,pop in masks[mode].items()}
            for s,cohort in [('paying',cell[:n]>0),('no_reported_charge',cell[:n]==0)]:
                row[s]=count(flag,masks[mode]['all']&cohort,b!=y)
            rows[key]=row
        full,extra=evidence(mode,ids,y,solo)
        orient=np.where(b,-1.,1.)[:,None]
        objections=(orient*full[:n]>0)&(orient*extra[:n]>0)
        previous=np.c_[objections[:,:3].any(1),objections[:,3:5].all(1),objections[:,5],objections[:,6:].any(1)].any(1)
        sign=orient[:,0]
        net=(scores[:,2]*sign>0)&((scores[:,2]-scores[:,1])*sign>0)
        for key,fl in [('neural_confirms_prior_objection',net&previous),
                       ('neural_only',net&~previous)]:
            rows[key]={s:count(fl,pop,b!=y) for s,pop in masks[mode].items()}
        result[mode]=rows
        print(mode,[(s,v['all'],v['paying'],v['no_reported_charge']) for s,v in rows.items() if 'paying' in v],flush=True)
    REPORT.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['generate','test','assess'])
    cmd=parser.parse_args().stage
    if cmd=='assess':
        assess()
    else:
        generate(cmd=='test')
