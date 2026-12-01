"""Repeat joint bill completion with different whole-order training partitions."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from complete_joint_manifest_fields_d01 import OUT as FIRST, TAGS as ORIGINAL, complete, features, manifest
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from six_scored_releases_d01 import load

OUT = ART / 'dec01_replicate_missing_receipt_donors'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/replicate_missing_receipt_donors_d01.json'
TAGS = ('receipt-repl-32539','receipt-repl-67411')


def decision(scores,parent,available):
    ordinary,nearest,multiple,placebo=((scores>=.5)!=parent[:,None]).T
    return available & nearest & multiple & ~ordinary & ~placebo


def run():
    ids,y,b,known,later,shared,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    groups=frame.PassengerId.str[:4].astype(int).to_numpy()
    raw,levels=manifest(frame)
    companion=matrices(frame)[-1]
    missing=~np.isfinite(raw)
    bill=missing[:,-5:].any(1)
    incomplete=missing.any(1)
    x=features(raw,levels,companion)
    early=~np.isin(groups[:n],np.unique(groups[:n][later]))
    wrong=y!=b[:n]
    def stats(mask):
        return dict(all=count(mask[:n],known,wrong),shared=count(mask[:n],known&shared[:n],wrong),
                    late=count(mask[:n],later,wrong),test=int(mask[n:].sum()))
    OUT.mkdir(exist_ok=True)
    plans=[]
    results={}
    for tag in ORIGINAL:
        with np.load(FIRST/f'{tag}.npz') as a:
            np.testing.assert_array_equal(ids,a['ids'])
            np.testing.assert_array_equal(y,a['y'])
            v=decision(a['scores'],b,bill)
            np.testing.assert_array_equal(v,a['stable_donors']&bill)
        plans.append(v)
    prior=np.stack(plans)
    prior_action=prior.sum(0)>=2
    results['original']=stats(prior_action)
    for tag in TAGS:
        fold=allocation(groups,tag,6)
        scores=np.full((len(ids),4),np.nan)
        for k in range(6):
            train=np.flatnonzero(early&(fold[:n]!=k))
            q=np.flatnonzero(bill&(fold==k))
            t=train[~incomplete[train]]
            assert not np.isin(groups[train],groups[q]).any()
            full=boost().fit(x[t],y[t])
            control=boost().fit(x[train],y[train])
            scores[q,0]=control.predict_proba(x[q])[:,1]
            scores[q,1:]=complete(raw,companion,levels,groups,train,q,missing[q],full,92719+k)
        assert np.isfinite(scores[bill]).all()
        rule=decision(scores,b,bill)
        plans.append(rule)
        region=known&bill[:n]
        results[tag]=dict(changes=stats(rule), among_initial_decisions=stats(rule&prior_action),
                  correct=((scores[:n][region]>=.5)==y[region,None]).sum(0).tolist())
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,scores=scores,rule=rule)
    additional=np.stack(plans[3:])
    confirmed=prior_action&additional.any(0)
    both=prior_action&additional.all(0)
    combined=np.stack(plans).sum(0)>=3
    results.update(confirmed_in_one=stats(confirmed),confirmed_in_both=stats(both),
                   majority_of_all_five=stats(combined))
    np.savez_compressed(OUT/'actions.npz',ids=ids,y=y,parent=b,
                        confirmed=confirmed,both=both,majority=combined)
    report=dict(reference=59194640,results=results,method=
        'Among passengers with at least one missing charge, use the rule fixed before the two new six-fold '
        'experiments. Native and unconditional-donor models must agree with the scored release, while the '
        'best matched donor and expectation over 16 matched donors both oppose it. Compare individual '
        'splits, agreement with the original repeat, and majority across all five. Every model excludes '
        'its query booking and all reserved later bookings.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(results)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
