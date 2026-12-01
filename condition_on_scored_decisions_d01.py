"""Estimate the unknown outcome by treating the incumbent decision as an observed second response."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from five_scored_releases_d01 import load
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from replicate_common_manifest_twins_n30 import allocations
from tabicl_pair_evidence_n30 import TAGS

OUT = ART/'dec01_condition_on_scored_decisions'
REPORT = ROOT/'reports/nov23_matched_learning_curve/condition_on_scored_decisions_d01.json'


def probabilities(x,b,y,train,ask):
    prior = boost().fit(x[train],y[train]).predict_proba(x[ask])[:,1]
    with_decision = np.column_stack((x,b))
    error = boost().fit(with_decision[train],b[train]!=y[train]).predict_proba(with_decision[ask])[:,1]
    four = 2*b[train].astype(int)+y[train].astype(int)
    joint_model = boost().fit(x[train],four)
    np.testing.assert_array_equal(joint_model.classes_,np.arange(4))
    joint = joint_model.predict_proba(x[ask]).reshape(-1,2,2)[np.arange(len(ask)),b[ask].astype(int)]
    # Conditional likelihood of the observed incumbent decision under each
    # outcome hypothesis. Neither query target nor query order is in training.
    evidence = []
    for value in (False,True):
        rows = train[y[train]==value]
        p = boost().fit(x[rows],b[rows]).predict_proba(x[ask])[:,1]
        evidence.append(np.where(b[ask],p,1-p))
    posterior = prior*evidence[1]/(prior*evidence[1]+(1-prior)*evidence[0])
    return np.column_stack((prior,np.where(b[ask],1-error,error),joint[:,1]/joint.sum(1),posterior))


def main():
    ids,y,b,known,later,same,hard = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId.to_numpy(str),ids)
    x = np.column_stack(matrices(frame))
    group = frame.PassengerId.str[:4].to_numpy()
    early = known & ~later
    assert not np.isin(group[:n][later], group[:n][early]).any()
    OUT.mkdir(exist_ok=True)
    plans,quality = {},{}
    for tag in TAGS:
        p = np.full((len(ids),4),np.nan)
        for tr,q in allocations(tag,ids,y,group):
            train = tr[early[tr]]
            assert not np.isin(group[train],group[q]).any()
            p[q] = probabilities(x,b,y,train,q)
        assert np.isfinite(p).all()
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,probabilities=p)
        quality[tag] = {k:np.mean((p[:n][m]>=.5)==y[m,None],axis=0).tolist()
                        for k,m in dict(known=known,later=later).items()}
        prior,error,joint,factored = ((p>=.5)!=b[:,None]).T
        plans[tag] = dict(error=error,joint=joint,factored=factored,posterior_agreement=joint & factored,
                          both_recover=joint & factored & ~prior,
                          all_three=joint & factored & error,posterior_over_error=joint & factored & ~error)
        print(tag,quality[tag],flush=True)
    sets = list(plans.values())
    plans['majority'] = {k:np.stack([s[k] for s in sets]).sum(0)>=2 for k in sets[0]}
    def stats(v):
        return dict(all=count(v[:n],known,y!=b[:n]),earlier=count(v[:n],early,y!=b[:n]),
                    later=count(v[:n],later,y!=b[:n]),test=int(v[n:].sum()))
    areas = dict(all=np.ones(len(ids),bool),five=same,shared=hard)
    result = {tag:{k:{label:stats(v&m) for label,m in areas.items()} for k,v in rules.items()} for tag,rules in plans.items()}
    result.update(quality=quality,columns=['raw','error_as_target','four_outcomes','conditional_decision_likelihood'],
                  method='Compare modelling the historical decision as input to error prediction, a joint '
                  'four-class response, or a feature-conditional measurement of the unknown outcome. Fits use '
                  'known earlier training bookings in each original split, never the later evaluation bookings. '
                  'All later bookings were withheld from training the new models, but the increasingly selected '
                  'historical decision itself comes from previously explored passenger labels.')
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    print(result['majority'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
