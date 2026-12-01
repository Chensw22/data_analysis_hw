"""Separate shared booking errors into count and assignment failures."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART, FEES, ROOT
from scored_missing_receipts_d01 import load

REPORT = ROOT / 'reports/nov23_matched_learning_curve/decompose_shared_booking_failures_d01.json'


def clustering(group, errors, compare, strata, peers, seed):
    rng = np.random.default_rng(seed)
    slots = pd.Series(np.flatnonzero(compare)).groupby(strata[compare]).agg(list)
    cells = [np.asarray(v) for v in slots if len(v) > 1]

    def statistic(missed):
        per_booking = np.bincount(group[missed], minlength=peers.size)
        return np.array([int((per_booking >= 2).sum()), int((per_booking * (per_booking - 1) // 2).sum()),
                         int((missed & (per_booking[group] > 1)).sum())])

    seen = statistic(errors)
    values = errors.copy()
    simulations = []
    for _ in range(399):
        for ix in cells:
            values[ix] = rng.permutation(errors[ix])
        simulations.append(statistic(values))
    null = np.asarray(simulations)
    return dict(columns=['bookings_with_multiple_errors', 'same_booking_error_pairs', 'errors_with_error_peer'],
                observed=seen.tolist(), conditional_null_mean=null.mean(0).tolist(),
                conditional_null_interval=np.quantile(null, [.025, .975], axis=0).tolist(),
                upper_tail=((1 + (null >= seen).sum(0)) / (len(null) + 1)).tolist(),
                shuffleable_rows=sum(len(v) for v in cells))


def run():
    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.read_csv(ROOT / 'data/raw/train.csv')
    np.testing.assert_array_equal(ids[:n], frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported)
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as archive:
        np.testing.assert_array_equal(archive['ids'], ids)
        confidence = archive['conf'][:n]
    group_name = frame.PassengerId.str[:4].to_numpy()
    _, group = np.unique(group_name, return_inverse=True)
    sizes = np.bincount(group)
    complete = known & (np.bincount(group, weights=known) == sizes)[group]
    multi = sizes[group] > 1
    vote = parent[:n]
    wrong = vote != y
    fp = np.bincount(group, weights=wrong & vote).astype(int)
    fn = np.bincount(group, weights=wrong & ~vote).astype(int)
    all_wrong = (fp + fn)[group] == sizes[group]
    mixed_directions = (fp[group] > 0) & (fn[group] > 0)
    equal_count = fp[group] == fn[group]
    multiple_wrong = (fp + fn)[group] > 1
    spending = frame[FEES].gt(0).to_numpy()
    paid = spending[:, [1, 2]].any(1).astype(int) + 2 * spending[:, [0, 3, 4]].any(1)
    margin = np.digitize(confidence, [.3, .8, 1.5, 2.5])
    cells = pd.DataFrame(dict(size=sizes[group].clip(1, 4), paid=paid, asleep=frame.CryoSleep.eq(True),
                              missing=frame[FEES].isna().any(axis=1), parent=vote, margin=margin))
    strata = pd.factorize(pd.MultiIndex.from_frame(cells))[0]

    def profile(mask):
        grouped_misses = mask & complete & multi & wrong
        eligible_fp = np.bincount(group, weights=grouped_misses & vote).astype(int)
        eligible_fn = np.bincount(group, weights=grouped_misses & ~vote).astype(int)
        # Pair as many in-scope errors as possible with opposite errors anywhere in the same booking.
        # Each pair containing two in-scope errors counts twice, and may be exchanged without changing the count.
        paired = np.minimum(eligible_fp, fn) + np.minimum(eligible_fn, fp)
        subgroup = dict(solo=int((mask & wrong & ~multi).sum()), multi_known=int(grouped_misses.sum()),
                        multi_partially_known=int((mask & wrong & multi & ~complete).sum()),
                        multi_correct_count=int((grouped_misses & equal_count).sum()),
                        multi_wrong_count=int((grouped_misses & ~equal_count).sum()),
                        multi_all_members_wrong=int((grouped_misses & all_wrong).sum()),
                        multi_single_member_wrong=int((grouped_misses & ~multiple_wrong).sum()),
                        multi_multiple_wrong_one_direction=int((grouped_misses & multiple_wrong & ~mixed_directions).sum()),
                        multi_opposite_direction_errors=int((grouped_misses & mixed_directions).sum()),
                        oracle_fixed_count_maximum=int(paired.sum()),
                        oracle_requires_count_change_at_least=int(grouped_misses.sum() - paired.sum()))
        size = [int((mask & wrong & (sizes[group] == k)).sum()) for k in range(1, sizes.max() + 1)]
        audit = clustering(group, grouped_misses, mask & complete & multi, strata, sizes, 83133)
        assert subgroup['solo'] + subgroup['multi_known'] + subgroup['multi_partially_known'] == sum(size)
        return dict(errors=int((mask & wrong).sum()), error_count_by_party_size=size, **subgroup, clustering=audit)

    scopes = dict(known=known, common=known & common[:n], persistent=known & persistent[:n], later=later)
    results = {name: profile(mask) for name, mask in scopes.items()}
    assert (results['common']['errors'], results['persistent']['errors']) == (1281, 623)
    REPORT.write_text(json.dumps(dict(reference=59199611, scopes=results,
        method='Count failures in complete locally comparable bookings, across all passenger sizes. Compare '
               'the number of bookings and pairs with same-booking errors to a conditional permutation baseline '
               'which preserves booking-size band, region of observed spending, charge missingness, cryosleep, '
               'parent decision and confidence bin. The oracle measures fixed-count reallocation headroom '
               'under exact knowledge of the outcomes.'), indent=2) + '\n')
    for name, v in results.items():
        print(name, v['errors'], v['solo'], v['multi_correct_count'], v['multi_wrong_count'],
              v['oracle_fixed_count_maximum'], v['clustering']['observed'], v['clustering']['conditional_null_mean'], flush=True)


if __name__ == '__main__':
    run()
