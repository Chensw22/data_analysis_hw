"""Measure whether fixed-budget shape constraints supply independent evidence to the leader."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from constrain_receipt_allocation_at_fixed_budget_d01 import OUT as SOURCE, TAGS, coordinates
from scored_missing_receipts_d01 import load
from transfer_receipt_sensitivity_to_leader_d01 import fit_offset

OUT=ART/'dec01_transfer_fixed_budget_order_evidence'
REPORT=ROOT/'reports/nov23_matched_learning_curve/transfer_fixed_budget_order_evidence_d01.json'
ARMS=('ordinary','allocation','reverse','ordered','both_directions')


def run():
    ids,y,parent,known,later,common,quiet,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    groups=frame.PassengerId.str[:4].to_numpy()
    budget,_,mixed=coordinates(frame)
    total=budget[:,0]
    share=budget[:,-1]
    active=np.r_[known&~later,np.zeros(len(ids)-n,bool)] & mixed
    assert not np.isin(groups[active],groups[:n][later]).any()
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as data:
        np.testing.assert_array_equal(ids,data['ids'])
        confidence=data['conf']
    wrong=parent[:n]!=y
    scopes=dict(all=known,common=known&common[:n],persistent=known&quiet[:n],late=later,
                mixed_negative=known&mixed[:n]&~parent[:n])
    def stats(mask):
        return {name:count(mask[:n],scope,wrong) for name,scope in scopes.items()} | {'test':int(mask[n:].sum())}
    results={}
    decisions=[]
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        with np.load(SOURCE/f'{tag}.npz') as archive:
            np.testing.assert_array_equal(ids,archive['ids'])
            np.testing.assert_array_equal(y,archive['y'])
            folds=archive['fold']
            charge,factorized,forward,reverse=(archive['scores']*np.where(parent,-1,1)[:,None]).T
        base=np.c_[parent,confidence,total,share,charge]
        composition=np.c_[base,factorized-charge]
        added=forward-factorized
        control=reverse-factorized
        # The same low-dimensional physical context is available for both the
        # expected and reversed monotonicity, with no testing of new thresholds.
        direction=lambda v: np.c_[v,v*share,v*(total-np.median(total[active]))]
        physical=direction(added)
        invalid=direction(control)
        features=(base,composition,np.c_[composition,invalid],np.c_[composition,physical],
                  np.c_[composition,physical,invalid])
        bank=allocation(groups,tag+'fixed-budget-review',4)
        scores=np.full((len(ids),len(ARMS)),np.nan)
        for k in range(4):
            for j in range(4):
                t=np.flatnonzero(active&(folds==k)&(bank!=j))
                q=np.flatnonzero(mixed&(folds==k)&(bank==j))
                assert not np.isin(groups[t],groups[q]).any()
                for i,design in enumerate(features):
                    scores[q,i]=fit_offset(design,-confidence,wrong,t,q)
        assert np.isfinite(scores[mixed]).all()
        baseline,comp,negative,positive,joined=(scores>0).T
        rules=dict(positive=positive, distinct=positive&~baseline&~comp&~negative,
                   confirmed=positive&joined&~baseline&~comp&~negative)
        decisions.append(rules)
        eligible=known&mixed[:n]
        results[tag]=dict(actions={key:stats(flag) for key,flag in rules.items()},
                          brier=np.square(expit(scores[:n][eligible])-wrong[eligible,None]).mean(0).tolist())
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=scores,**rules)
    results['repeated']={key:stats(np.stack([r[key] for r in decisions]).sum(0)>=2) for key in decisions[0]}
    REPORT.write_text(json.dumps(dict(reference=59199611,arms=ARMS,results=results,method=
        'Using the same outer held model and other early held-out bookings as calibration rows, '
        'learn when to accept the expected budget allocation effect, the reversed effect, or both. '
        'Every arm sees the same archived confidence and the same physical context. '
        'Only changes to mixed receipts are assessed. Reserved later outcomes never train the correction.'),
        indent=2)+'\n')
    print(results['repeated'])


if __name__=='__main__':
    with threadpool_limits(1):
        run()
