"""Measure unique and shared corrections by three full-roster models at fixed levels of incumbent confidence."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from average_manifest_dependence_trees_n30 import OUT as TREES
from crossfit_pairwise_manifest_evidence_n30 import OUT as PAIRS
from four_tied_releases_n30 import data
from locate_unrecovered_passengers_n30 import inventory
from parity_receipt_conditioning_n30 import OUT as PARITY

OUT = ART / 'nov30_broad_agreement_repairs'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/count_broad_agreement_repairs_n30.json'


def run():
    f,y,_,ids,folds,conf,base,masks,_,same = data()
    n = len(y)
    lookup = pd.Index(ids)
    b = base['random']
    agree = same['random'] & same['ordered'] & (b == base['ordered'])
    silent,covered = inventory(f,y,ids,folds,conf,base)
    persistent = silent & ~covered & agree[:n]
    assert (persistent & (b[:n] != y)).sum() == 512
    with np.load(PARITY/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        np.testing.assert_array_equal(z['y'],y)
        np.testing.assert_array_equal(z['agree'],agree)
        parity = z['2_noise']

    tree_votes = []
    pair_votes = []
    signed = np.where(b,-1,1)
    for tag in [*folds,'30617']:
        with np.load(TREES/f'{tag}.npz') as z:
            np.testing.assert_array_equal(z['ids'],ids)
            np.testing.assert_array_equal(z['y'],y)
            tree_votes.append(z['raw'][:,2]*signed > 0)
            fold = z['fold']
        score = np.full(len(ids),np.nan)
        for k in range(8):
            with np.load(PAIRS/f'{tag}_{k}.npz') as z:
                q = lookup.get_indexer(z['ids'])
                assert (q>=0).all() and np.isnan(score[q]).all()
                np.testing.assert_array_equal(z['t'],np.flatnonzero(fold!=k))
                np.testing.assert_array_equal(z['labels'],y[z['t']])
                score[q] = z['scores'][:,2]
        assert np.isfinite(score).all()
        pair_votes.append(score*signed > 0)
    votes = {'joint_receipt':parity,'all_trees':agree & (np.stack(tree_votes).sum(0)>=2),
             'learned_pairs':agree & (np.stack(pair_votes).sum(0)>=2)}
    total = np.stack(list(votes.values())).sum(0)
    paid = f[FEES].gt(0).any(axis=1).to_numpy()
    zones = dict(all=masks['random']['all'], later=masks['random']['new_orders'],
                 persistent=persistent, paid_misses=persistent & paid[:n] & ~b[:n],
                 no_paid_false_positives=persistent & ~paid[:n] & b[:n])
    def measure(flag):
        return dict(**{k:count(flag[:n],m,y!=b[:n]) for k,m in zones.items()},test=int(flag[n:].sum()))
    plans = {**votes, 'any':total>0, 'two_or_more':total>=2, 'all_three':total==3}
    for a,c in combinations(votes,2):
        plans[a+'__'+c] = votes[a]&votes[c]
    levels = dict(under_60=conf<np.log(1.5), from_60_to_75=(conf>=np.log(1.5))&(conf<np.log(3)),
                  at_least_75=conf>=np.log(3))
    assert np.all(np.stack(list(levels.values())).sum(0)==1)
    groups = {key:{name:measure(keep & plans[name]) for name in ('any','two_or_more','all_three')}
              for key,keep in levels.items()}
    report = dict(plans={k:measure(flag) for k,flag in plans.items()},
                  exclusive={k:measure(flag & (total==1)) for k,flag in votes.items()},
                  by_incumbent_confidence=groups, untouched=measure(agree & (total==0)),
                  method='All comparisons are relative to four scored files that agree. Each family must object on at '
                         'least two of its three whole-booking partitions. Confidence bins refer to the magnitude '
                         'of the frozen incumbent proxy log odds. Untouched counts split errors and controls, '
                         'not proposed corrections; agreement across splits does not create new validation labels.')
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,incumbent=b,eligible=agree,confidence=conf,**votes)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print({k:(v['all'],v['persistent'],v['test']) for k,v in report['plans'].items()},flush=True)
    print('Confidence',groups,flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
