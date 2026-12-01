"""Refit the fixed directional rule across new whole-booking supports."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from estimate_directional_booking_context_d01 import ARMS, OUT as ORIGINAL, representation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec01_replicate_directional_booking_context'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/replicate_directional_booking_context_d01.json'
TAGS = ('directional-support-81937', 'directional-support-62791')
FOLDS = 6


def disagreements(scores, reference):
    plain, symmetric, fake, real = ((scores >= 0) != reference[..., None]).T
    return real & ~(plain | symmetric | fake)


def run():
    ids, y, parent, known, late, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{v}.csv', usecols=lambda c: c != 'Name')
                       for v in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    np.testing.assert_array_equal(frame.Transported.iloc[:n], y)
    groups = frame.PassengerId.str[:4].astype(int).to_numpy()
    early = ~np.isin(groups[:n], groups[:n][late])
    numeric = np.column_stack((*matrices(frame), groups / groups.max()))
    context, directional, placebo = representation(frame, groups)
    pooled = np.column_stack((numeric, context))
    designs = (numeric, pooled, np.column_stack((pooled, placebo)), np.column_stack((pooled, directional)))
    wrong = y != parent[:n]
    regions = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=late)

    def stats(flag):
        return {k: count(flag[:n], m, wrong) for k, m in regions.items()} | {'test': int(flag[n:].sum())}

    with np.load(ORIGINAL / 'actions.npz') as first:
        for field, expected in (('ids', ids), ('y', y), ('parent', parent)):
            np.testing.assert_array_equal(first[field], expected)
        frozen = first['real_only']
    assert np.count_nonzero(frozen[n:]) == 22
    test = np.arange(n, len(ids))
    OUT.mkdir(exist_ok=True)
    results, votes = {}, []
    for tag in TAGS:
        fold = allocation(groups[:n], tag, FOLDS)
        local_scores = np.full((n, len(ARMS)), np.nan)
        test_scores = np.full((FOLDS, len(test), len(ARMS)), np.nan)
        for k in range(FOLDS):
            t = np.flatnonzero(early & (fold != k))
            q = np.flatnonzero(fold == k)
            ask = np.r_[q, test]
            assert not np.isin(groups[t], groups[ask]).any()
            for j, design in enumerate(designs):
                predicted = boost().fit(design[t], y[t]).predict(design[ask], raw_score=True)
                local_scores[q, j] = predicted[:len(q)]
                test_scores[k, :, j] = predicted[len(q):]
        assert np.isfinite(local_scores).all() and np.isfinite(test_scores).all()
        test_votes = np.stack([disagreements(p, parent[n:]) for p in test_scores])
        replicated = np.r_[disagreements(local_scores, parent[:n]), test_votes.sum(0) >= 4]
        votes.append(replicated)
        results[tag] = dict(correct=dict(zip(ARMS, ((local_scores[known] >= 0) == y[known, None]).sum(0).tolist())),
                            actions=stats(replicated), frozen_intersection=stats(replicated & frozen),
                            frozen_test_votes=[int((frozen[n:] & v).sum()) for v in test_votes],
                            frozen_test_at_least=[int((frozen[n:] & (test_votes.sum(0) >= j)).sum()) for j in (1, 3, 4, 6)])
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, parent=parent, local=local_scores,
                            test=test_scores, replicated=replicated)
        print(tag, results[tag], flush=True)
    joint = votes[0] & votes[1]
    report = dict(reference=59199611, frozen=stats(frozen), splits=results, both_new=stats(joint),
                  frozen_both_new=stats(joint & frozen),
                  frozen_either_new=stats((votes[0] | votes[1]) & frozen),
                  method='Freeze the original three-split directional population. Refit the exact four designs '
                         'in two new six-fold booking assignments, always excluding reserved later bookings '
                         'from fitting. Each held fold also predicts the public test, giving six actual test '
                         'models per assignment with different training support. A test objection needs at '
                         'least four of six fits to agree in each assignment.')
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    print(report['frozen_both_new'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
