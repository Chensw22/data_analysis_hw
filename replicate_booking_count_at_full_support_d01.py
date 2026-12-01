"""Check the predefined joint count rule with more training bookings per fold."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from match_disputed_booking_totals_d01 import OUT as EARLIER, REPLICATION, TAGS, fit_fold
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT=ART/'dec01_replicate_booking_count_at_full_support'
REPORT=ROOT/'reports/nov23_matched_learning_curve/replicate_booking_count_at_full_support_d01.json'
TESTS=('booking-count-six-36887','booking-count-six-75869')


def run():
    ids,y,parent,known,later,common,quiet,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    groups=frame.PassengerId.str[:4].astype(int).to_numpy()
    bookings=list(frame.groupby(groups,sort=True).indices.values())
    early=~np.isin(groups[:n],np.unique(groups[:n][later]))
    blocks=matrices(frame)
    views=[np.column_stack(blocks),np.column_stack([blocks[0],blocks[1]]),
           np.column_stack([blocks[1],blocks[2],blocks[3]])]
    bills=frame[FEES].fillna(0).to_numpy()
    asleep=frame.CryoSleep.eq(True).to_numpy()
    age=frame.Age.fillna(28).to_numpy()
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as archive:
        np.testing.assert_array_equal(ids,archive['ids'])
        conf=archive['conf']
    initial=[]
    for tag in TAGS+REPLICATION:
        with np.load(EARLIER/f'{tag}.npz') as archive:
            np.testing.assert_array_equal(ids,archive['ids'])
            np.testing.assert_array_equal(y,archive['y'])
            initial.append(archive['strict'])
    votes=np.stack(initial).sum(0)
    prior=votes>=3
    wrong=y!=parent[:n]
    scopes=dict(all=known,common=known&common[:n],persistent=known&quiet[:n],late=later)
    def stats(v):
        return {name:count(v[:n],mask,wrong) for name,mask in scopes.items()}|{'test':int(v[n:].sum())}
    results={}
    fresh=[]
    OUT.mkdir(exist_ok=True)
    for tag in TESTS:
        part=allocation(groups,tag,6)
        bank=allocation(groups,tag+'-pilot',3)
        selected=np.zeros(len(ids),bool)
        for k in range(6):
            selected|=fit_fold(views,y,parent,known,early,groups,bookings,bills,age,asleep,conf,part,k,bank)[0]['strict']
        fresh.append(selected)
        results[tag]=dict(all=stats(selected),existing=stats(selected&prior))
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=part,strict=selected)
    flags=np.stack(fresh)
    rules=dict(initial_rule=prior, corroborated_by_one=prior&flags.any(0),
               corroborated_by_both=prior&flags.all(0), majority_of_seven=votes+flags.sum(0)>=4)
    for v in rules.values():
        assert np.unique(groups[v]).size==int(v.sum())
    report=dict(reference=59199611,individual=results,rules={name:stats(v) for name,v in rules.items()},
        method='Use the same 24-neighbour joint rule and no new predictors. Two new six-fold booking splits '
               'increase the number of learning orders relative to the original four-fold runs. Continue '
               'to exclude the reserved later orders. The two new partitions refit on previously available '
               'local outcomes. No independent leaderboard feedback entered selection.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(OUT/'actions.npz',ids=ids,y=y,parent=parent,**rules)
    print(report)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
