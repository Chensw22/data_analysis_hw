"""Replicate exact-profile votes for broad unresolved cases on two further booking allocations."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from age_hazard_evidence_n29 import ART, ROOT, count
from compare_common_error_twins_n30 import evidence, keys
from crossfit_pairwise_manifest_evidence_n30 import OUT as FOLDS
from export_mixed_service_identity_evidence_n30 import paired_order_uncertainty
from route_consensus_age_receipt_n30 import membership
from tabicl_pair_evidence_n30 import TAGS

OUT = ART / 'nov30_replicate_common_manifest_twins'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/replicate_common_manifest_twins_n30.json'


def allocations(tag, ids, y, group):
    n = len(y)
    if tag in TAGS:
        idx = pd.Index(ids)
        for k in range(8):
            with np.load(FOLDS / f'{tag}_{k}.npz') as z:
                q = idx.get_indexer(z['ids'])
                t = z['t']
                assert (q >= 0).all()
                np.testing.assert_array_equal(z['labels'], y[t])
                yield t,q
    else:
        fold = np.full(n, -1)
        for k, (_,h) in enumerate(GroupKFold(8, shuffle=True, random_state=int(tag)).split(y, groups=group[:n])):
            fold[h] = k
        assert (fold >= 0).all()
        test_fold = membership(group[n:], tag, group[:n], fold)
        for k in range(8):
            yield np.flatnonzero(fold != k), np.r_[np.flatnonzero(fold == k), n + np.flatnonzero(test_fold == k)]


def policies(votes):
    original = votes[:3].sum(0) >= 2
    return dict(original=original, extra_one=votes[3], extra_two=votes[4],
                majority_five=votes.sum(0) >= 3, original_plus_either=original & votes[3:].any(0),
                original_plus_both=original & votes[3:].all(0))


def main():
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f) for f in ('train.csv','test.csv')],ignore_index=True)
    with np.load(ART / 'nov30_release_and_protocol_disagreement/aligned.npz') as a:
        ids,y,b,known,later = (a[k] for k in ('ids','y','reference','known','later'))
        scope = (a['historical_quiet'] | a['other_common']) & ~(a['votes'].sum(0) >= 2).any(1)
    n = len(y)
    np.testing.assert_array_equal(frame.PassengerId.to_numpy(str),ids)
    group = frame.PassengerId.str[:4].to_numpy()
    key = keys(frame)['deck_side']
    votes = []
    for tag in (*TAGS,'50789','62081'):
        support = np.zeros(len(ids),int)
        vote = np.zeros(len(ids),bool)
        for t,q in allocations(tag,ids,y,group):
            pos, size = evidence(key,group,y,t,q)
            against = np.where(b[q],size-pos,pos)
            vote[q] = scope[q] & (size >= 2) & (against > size/2)
            support[q] += 1
        assert np.all(support == 1)
        votes.append(vote)
    votes = np.stack(votes)
    rows = {}
    wrong = y != b[:n]
    for k,change in policies(votes).items():
        rows[k] = dict(all=count(change[:n],known,wrong),earlier=count(change[:n],known & ~later,wrong),
                       later=count(change[:n],later,wrong),test=int(change[n:].sum()),
                       order_bootstrap=paired_order_uncertainty(group[:n],known,change[:n],wrong))
    assert rows['original']['all'] == {'fixed':40,'harmed':34}
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'aligned.npz',ids=ids,y=y,reference=b,votes=votes)
    result = dict(results=rows, method='Replicate recorded age, home, route, sleep, VIP, all five charges, '
                  'deck and side matches. Original votes need at least two other training bookings; ties keep '
                  'the parent. Two independently allocated eight-fold replicas keep these definitions and '
                  'the original nine-model agreement population fixed. Replicas share labels with original trials.')
    REPORT.write_text(json.dumps(result,indent=2) + '\n')
    print({k:(v['all'],v['earlier'],v['later'],v['test']) for k,v in rows.items()})


if __name__ == '__main__':
    main()
