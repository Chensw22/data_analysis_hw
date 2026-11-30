"""Learn when to override a model under three proxy incumbents and transfer the rule to the scored file."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count
from learn_model_disputes_n30 import folds,held_calibration,inputs
from tabicl_pair_evidence_n30 import TAGS

OUT=ART/'nov30_transfer_challenger_reliability'
REPORT=ROOT/'reports/nov23_matched_learning_curve/transfer_challenger_reliability_n30.json'


def design(r,other,context):
    sign=np.where(r>=0,1.,-1.)
    m=np.minimum(abs(r),6.)
    support=other*sign[:,None]
    opposed=(support<0).mean(1)
    scaled=np.tanh(support/2)
    evidence=np.c_[scaled,scaled.min(1),scaled.mean(1),scaled.max(1),opposed]
    return np.c_[m,sign,evidence,context,opposed[:,None]*context,m[:,None]*evidence]


def models(features,target):
    logreg=LogisticRegression(C=.3,max_iter=300).fit(features,target)
    flexible=HistGradientBoostingClassifier(max_iter=75,max_leaf_nodes=7,min_samples_leaf=40,
                        learning_rate=.06,l2_regularization=6,random_state=38091).fit(features,target)
    return logreg,flexible


def run():
    ids,y,_,_,conf,masks,hard,g,ctx=inputs();n=len(y)
    with np.load(ART/'nov30_release_and_protocol_disagreement/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
        parent=z['reference'];common=z['other_common'];quiet=z['historical_quiet'];discord=z['release_disagreement']
    # A transformer's proxy never uses transformer variants as witnesses. Both
    # boosted tabular models are withheld together when either is the reference.
    roles=[(0,[1,2,3,4,5]),(1,[0,3,4,5]),(5,[0,1,2,3,4])]
    incumbent=np.where(parent,1.,-1.)*np.maximum(conf,1e-8)
    OUT.mkdir(exist_ok=True);voting={};measurements={}
    for tag in TAGS:
        pred=np.full((len(ids),len(roles),2),np.nan)
        surrogate=np.full((len(ids),len(roles),2),np.nan)
        original_vote=np.zeros((len(ids),len(roles)),bool)
        actual=np.empty((n,len(roles)),bool)
        for query,s in folds(tag,ids,y,g):
            local=query[query<n];ln=len(local)
            for j,(anchor,witness) in enumerate(roles):
                original=s[:,anchor];x=design(original,s[:,witness],ctx[query])
                original_vote[query,j]=original>=0
                challenge=design(incumbent[query],s[:,witness],ctx[query])
                target=(original[:ln]>=0)!=y[local];actual[local,j]=target
                for t,q in held_calibration(local,g[query],n,78143):
                    for k,model in enumerate(models(x[t],target[t])):
                        pred[query[q],j,k]=model.predict_proba(challenge[q])[:,1]
                        surrogate[query[q],j,k]=model.predict_proba(x[q])[:,1]
        assert np.isfinite(surrogate).all() and np.isfinite(pred).all()
        measurements[tag]=dict(native_failure_rate=actual.mean(0).tolist(),
              native_policy_net=np.sum(np.where(actual[:,:,None],1,-1)*(surrogate[:n]>.5),axis=0).tolist())
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,probability=pred,native=surrogate,original=original_vote)
        high=pred>.5
        voting[tag]=dict(linear_majority=high[:,:,0].sum(1)>=2,tree_majority=high[:,:,1].sum(1)>=2,
                         both_majorities=(high.sum(1)>=2).all(1),all_proxies=high.all(1).all(1),
                         paired_proxy_majority=high.all(2).sum(1)>=2)
    banks=list(voting.values());voting['majority']={k:np.stack([v[k] for v in banks]).sum(0)>=2 for k in banks[0]}
    def score(flag):
        wrong=parent[:n]!=y
        return dict(all=count(flag[:n],masks['all'],wrong),later=count(flag[:n],masks['later'],wrong),
                    other_common=count(flag[:n],common[:n]&masks['all'],wrong),
                    quiet=count(flag[:n],quiet[:n],wrong),last435=count(flag[:n],hard[:n],wrong),
                    released_disagreement=count(flag[:n],discord[:n]&masks['all'],wrong),
                    test=int(flag[n:].sum()),other_common_test=int((flag&common)[n:].sum()))
    report={tag:{k:score(v) for k,v in plans.items()} for tag,plans in voting.items()}
    report.update(proxy_diagnostics=measurements,method='In each outer holdout use three quarters of its bookings to learn '
                  'when each of three proxy incumbents is wrong. Features use its own signed margin, other architectures '
                  'and passenger context. For an untouched booking substitute the actual scored reference decision and '
                  'its archived proxy margin. The scored reference never supplies a feature or label in meta-training.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(measurements,report['majority'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
