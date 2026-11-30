"""Calibrate transformer and boosted experts on bookings excluded by all their base fits."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count
from compare_transformer_and_boosted_pairs_n30 import BOOST,NEURAL,TAGS
from route_consensus_age_receipt_n30 import membership

OUT=ART/'nov30_calibrate_broad_pair_experts'
REPORT=ROOT/'reports/nov23_matched_learning_curve/calibrate_broad_pair_experts_n30.json'


def calibrate(scores,context,y,train,query):
    raw=scores[:,[0,2]]
    # Contrasts add information to the raw models; keeping or removing them
    # provides matched controls on precisely the same labelled calibration orders.
    lift=scores[:,[1,3,4]]-scores[:,[0,2,2]]
    together=np.c_[raw,lift]
    adaptive=np.c_[together,context,(context[:,:,None]*together[:,None,:]).reshape(len(scores),-1)]
    result=[]
    for x in (raw,together,adaptive):
        model=LogisticRegression(C=.25,max_iter=200).fit(x[train],y[train])
        result.append(model.decision_function(x[query]))
    return np.column_stack(result)


def run():
    with np.load(NEURAL/'reference.npz') as z:
        ids=z['ids'];y=z['y'];b=z['incumbent'];agree=z['eligible']
        masks={k:z[k] for k in ['all','later','persistent']}
    with np.load(ART/'nov30_complete_dissent_panel/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);scope=z['scope512']
        np.testing.assert_array_equal(scope[:len(y)],masks['persistent'])
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/name) for name in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId.to_numpy(str),ids)
    g=f.PassengerId.str[:4].to_numpy();idx=pd.Index(ids);n=len(y)
    bills=f[FEES].gt(0).to_numpy()
    context=np.c_[bills[:,[1,2]].any(1),bills[:,[0,3,4]].any(1),f[FEES].isna().any(axis=1),
                  f.Age.lt(13),f.CryoSleep.eq(True),pd.Series(g).map(pd.Series(g).value_counts()).gt(1)].astype(float)
    votes={}; accuracy={}
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        pred=np.full((len(ids),3),np.nan)
        for k in range(8):
            with np.load(NEURAL/f'pred_{tag}_{k}.npz') as a,np.load(BOOST/f'{tag}_{k}.npz') as z:
                np.testing.assert_array_equal(a['ids'],z['ids'])
                q=idx.get_indexer(a['ids']);local=q[q<n]
                assert not np.isin(g[z['t']],g[q]).any()
                scores=np.c_[logit(a['scores'].clip(.001,.999)),z['scores']]
            inner=np.empty(len(local),int)
            for j,(_,h) in enumerate(GroupKFold(4,shuffle=True,random_state=7211).split(local,groups=g[local])):
                inner[h]=j
            # Use a deterministic test allocation to match 3/4 of the original
            # outer holdout for calibration, just as for locally evaluated queries.
            testroute=membership(g[q[q>=n]],'7211',g[local],inner)%4
            assigned=np.r_[inner,testroute]
            np.testing.assert_array_equal(q[:len(local)],local)
            cq=context[q]
            for j in range(4):
                cal=np.flatnonzero(inner!=j);qq=np.flatnonzero(assigned==j)
                assert not np.isin(g[q[cal]],g[q[qq]]).any()
                pred[q[qq]]=calibrate(scores,cq,y[local],cal,qq)
        assert np.isfinite(pred).all()
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,logits=pred)
        accuracy[tag]=((pred[:n]>=0)==y[:,None]).mean(0).tolist()
        raw,full,contextual=(pred*np.where(b,-1.,1.)[:,None]).T
        rules=dict(full=full>0,contextual=contextual>0,both=(full>0)&(contextual>0),
                   reverse=(raw<=0)&(full>0)&(contextual>0),only_context=(full<=0)&(contextual>0))
        votes[tag]={k:v&agree for k,v in rules.items()}
    three=list(votes.values())
    votes['majority']={k:np.stack([v[k] for v in three]).sum(0)>=2 for k in three[0]}
    def measure(v):
        return dict(**{k:count(v[:n],m,y!=b[:n]) for k,m in masks.items()},test=int(v[n:].sum()),
                    in_scope_test=int((scope[n:]&v[n:]).sum()))
    report={tag:{k:measure(v) for k,v in bank.items()} for tag,bank in votes.items()}
    report.update(accuracy=accuracy,method='Nested disjoint booking calibration. Original outer training fits all experts; '
                  'three quarters of that same outer holdout calibrate predictions, with the remaining quarter and assigned '
                  'test bookings evaluated. Incumbent decisions and historic-population membership are not used in fitting.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(report['majority'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
