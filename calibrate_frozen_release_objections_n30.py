"""Calibrate the error rate of a scored reference as the number and identity of objections vary."""
import json
import zlib

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count
from earth_zero_route_side_surfaces_n30 import linear_basis
from learn_model_disputes_n30 import folds,held_calibration,inputs
from tabicl_pair_evidence_n30 import TAGS

OUT=ART/'nov30_calibrate_frozen_release_objections'
REPORT=ROOT/'reports/nov23_matched_learning_curve/calibrate_frozen_release_objections_n30.json'


def features(m,sign,v,context):
    fraction=v.mean(1)
    margin=linear_basis(expit(m),[.5,.6,.75,.9,.99,1.])[:,:-1]
    counts=linear_basis(fraction,[0,1/3,.5,2/3,1.])[:,:-1]
    base=np.c_[margin,sign,context]
    curved=np.c_[base,counts,(counts[:,:,None]*margin[:,None,:]).reshape(len(m),-1)]
    named=np.c_[curved,v,(v[:,:,None]*context[:,None,:3]).reshape(len(m),-1),
                ((2*sign-1)[:,None]*v)]
    return [base,curved,named]


def run():
    ids,y,_,_,conf,masks,hard,g,ctx=inputs();n=len(y)
    with np.load(ART/'nov30_release_and_protocol_disagreement/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
        b=z['reference'];ballots=z['votes'];district=z['other_common'];quiet=z['historical_quiet'];discord=z['release_disagreement']
    target=y!=b[:n];known=masks['all']
    OUT.mkdir(exist_ok=True);policies={};native={}
    for it,tag in enumerate(TAGS):
        values=np.full((len(ids),2,3),np.nan)
        for q,_ in folds(tag,ids,y,g):
            local=q[q<n]
            x=features(conf[q],b[q].astype(float),ballots[it,q].astype(float),ctx[q])
            for cal,h in held_calibration(local,g[q],n,9173):
                cal=cal[known[q[cal]]]
                for j,t in enumerate([cal,cal[district[q[cal]]]]):
                    for model_id,xx in enumerate(x):
                        clf=LogisticRegression(C=.25,max_iter=250)
                        clf.fit(xx[t],target[q[t]])
                        values[q[h],j,model_id]=clf.predict_proba(xx[h])[:,1]
        assert np.isfinite(values).all()
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,probability=values)
        compare=masks['all']&district[:n]
        native[tag]=dict(errors=int(target[compare].sum()),brier=np.mean((values[:n][compare]-target[compare,None,None])**2,axis=0).tolist())
        base,curve,named=values.transpose(2,0,1)
        rules=dict(all_named=named[:,0]>.5,district_named=named[:,1]>.5,
                   both_named=(named>.5).all(1),both_curves=(curve>.5).all(1),
                   corroborated=(np.minimum(curve,named)>.5).all(1),
                   objections_only=(np.minimum(curve,named)>.5).all(1)&(base<=.5).all(1))
        policies[tag]={k:district&v for k,v in rules.items()}
    sets=list(policies.values());policies['majority']={k:np.stack([v[k] for v in sets]).sum(0)>=2 for k in sets[0]}
    def measure(v):
        return dict(all=count(v[:n],known,target),later=count(v[:n],masks['later'],target),
                    prior=count(v[:n],known&~masks['later'],target),test=int(v[n:].sum()))
    report={tag:{k:measure(v) for k,v in bank.items()} for tag,bank in policies.items()}
    report.update(calibration=native,method='Post-hoc calibration of frozen incumbent and earlier eligibility replay. New challenger '
                  'votes and held query scores use the same original fold; other bookings in that fold supply calibration outcomes. '
                  'Compare trust in the incumbent proxy alone, adding nonlinear vote counts, and adding challenger identities. '
                  'The historical releases, population choices and labels were previously used in development.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(native,report['majority'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
