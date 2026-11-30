"""Measure how much shared error can be distinguished using exact published passenger fields."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from crossfit_pairwise_manifest_evidence_n30 import OUT as FOLDS
from tabicl_pair_evidence_n30 import TAGS

REPORT = ROOT / 'reports/nov23_matched_learning_curve/compare_common_error_twins_n30.json'


def keys(frame):
    registration = ['Age', 'HomePlanet', 'Destination', 'CryoSleep', 'VIP', *FEES]
    cabin = frame.Cabin.str.split('/', expand=True)
    features = frame[registration].copy()
    group = frame.PassengerId.str[:4]
    layouts = {}
    for label, fields in [('personal', {}), ('deck_side', {'deck':cabin[0], 'side':cabin[2]}),
                          ('party', {'size':group.map(group.value_counts()), 'slot':frame.PassengerId.str[5:]}),
                          ('exact_cabin', {'number':cabin[1]})]:
        features = features.assign(**fields)
        layouts[label] = features.groupby(list(features), dropna=False, sort=False).ngroup().to_numpy()
    return layouts


def evidence(key, group, y, train, ask):
    assert not np.isin(group[train], group[ask]).any()
    # Each distinct booking has the same vote, even if many members have the same profile.
    table = pd.DataFrame(dict(profile=key[train], booking=group[train], y=y[train]))
    orders = table.groupby(['profile','booking']).y.mean().groupby('profile').agg(['sum','size'])
    values = orders.reindex(key[ask]).fillna(0).to_numpy()
    return values[:, 0], values[:, 1]


def main():
    f = pd.concat([pd.read_csv(ROOT / 'data/raw' / v) for v in ('train.csv','test.csv')], ignore_index=True)
    with np.load(ART / 'nov30_release_and_protocol_disagreement/aligned.npz') as a:
        ids, y, b, known, later = (a[k] for k in ('ids','y','reference','known','later'))
        scope = (a['other_common'] | a['historical_quiet']) & ~(a['votes'].sum(0) >= 2).any(1)
    n = len(y)
    np.testing.assert_array_equal(f.PassengerId.to_numpy(str), ids)
    idx = pd.Index(ids)
    group = f.PassengerId.str[:4].to_numpy()
    paid = f[FEES].gt(0).to_numpy()
    zero = ~paid.any(1)
    mixed = paid[:,[1,2]].any(1) & paid[:,[0,3,4]].any(1)
    regions = dict(all=scope, no_positive_false_alarms=scope & b & zero,
                   mixed_missed_transported=scope & ~b & mixed)
    wrong = y != b[:n]
    result = {}
    for label,key in keys(f).items():
        # Count witnesses and best possible in-sample classifier using only this key.
        table = pd.DataFrame(dict(profile=key[:n], booking=group[:n], y=y))
        totals = table.groupby('profile').y
        own = table.groupby(['profile','booking']).y
        positives = totals.transform('sum') - own.transform('sum')
        others = totals.transform('size') - own.transform('size')
        opposite = np.where(y, others-positives, positives)
        desc = {}
        for d,m in regions.items():
            observed = m[:n] & known
            aggregate = table[observed].groupby('profile').y.agg(['sum','size'])
            desc[d] = dict(shared_errors=int((observed & wrong).sum()),
                           opposite_outcome_in_another_booking=int((observed & wrong & (opposite > 0)).sum()),
                           has_any_other_booking=int((observed & wrong & (others > 0)).sum()),
                           empirical_min_errors_within_this_region=int(np.minimum(
                               aggregate['sum'], aggregate['size']-aggregate['sum']).sum()))
        plans = []
        support = []
        for tag in TAGS:
            votes = np.zeros(len(ids), bool)
            multiple = votes.copy()
            for k in range(8):
                with np.load(FOLDS / f'{tag}_{k}.npz') as z:
                    train = z['t']
                    q = idx.get_indexer(z['ids'])
                    assert (q >= 0).all()
                    np.testing.assert_array_equal(z['labels'],y[train])
                positive, size = evidence(key, group, y, train, q)
                # Use at least two separate labelled bookings to propose a strict majority.
                against = np.where(b[q], size - positive, positive)
                votes[q] = (size >= 2) & (against > size/2)
                multiple[q] = size >= 2
            plans.append(votes)
            support.append(multiple)
        flag = np.stack(plans).sum(0) >= 2
        enough = np.stack(support).sum(0) >= 2
        def score(m):
            use = flag & m
            return dict(all=count(use[:n], known, wrong), later=count(use[:n], later, wrong),
                        test=int(use[n:].sum()), test_with_two_booking_support=int((m[n:] & enough[n:]).sum()))
        result[label] = dict(witnesses=desc, cross_fitted={d:score(m) for d,m in regions.items()})
    result['method'] = ('Witnesses use observed labels and identify opposite outcomes in distinct bookings. '
                        'The finite sample minimum applies only to a deterministic classifier restricted to the '
                        'indicated fields and selected population. In the prediction test, use equal weights per '
                        'separate training booking, at least two bookings, and require strict majority in two '
                        'of three held-out allocations. Missing values remain separate from known zeros.')
    REPORT.write_text(json.dumps(result, indent=2) + '\n')
    print({k:(r['witnesses']['no_positive_false_alarms'],r['cross_fitted']['all'])
           for k,r in result.items() if k != 'method'}, flush=True)


if __name__ == '__main__':
    main()
