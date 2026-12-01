"""Train a full-roster student on unlabeled examples disputed by complementary teachers."""
import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec01_distill_disagreement_between_manifest_views'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/distill_disagreement_between_manifest_views_d01.json'
MODELS = ('native', 'agreement', 'mean_disputed', 'calibrated_disputed', 'calibrated_opinion')


def teacher_predictions(views, y, train, query):
    return np.column_stack([
        boost().fit(x[train], y[train]).predict_proba(x[query])[:, 1] for x in views
    ])


def opinion_features(p, strata):
    odds = logit(p.clip(.015, .985)) / 3
    return np.column_stack((odds, strata, (odds[:, :, None] * strata[:, None, :]).reshape(len(p), -1)))


def student(x, y, train, query, pseudo, p, seed):
    weight = np.r_[np.ones(len(train)), np.full(len(pseudo), .4 * len(train) / max(1, len(pseudo)))]
    learner = CatBoostClassifier(iterations=220, depth=6, learning_rate=.065, l2_leaf_reg=5,
                                 loss_function='CrossEntropy', random_seed=seed, thread_count=2,
                                 verbose=False, allow_writing_files=False)
    learner.fit(x[np.r_[train, pseudo]], np.r_[y[train].astype(float), p], sample_weight=weight)
    return learner.predict_proba(x[query])[:, 1]


def fit_fold(views, strata, group, y, train, query, pool, seed):
    assert not np.isin(group[train], group[np.r_[query, pool]]).any()
    assert np.unique(pool).size == len(pool)
    inner = allocation(group[train], seed, 3)
    honest = np.empty((len(train), len(views)))
    for k in range(3):
        fit, hold = train[inner != k], train[inner == k]
        assert not np.isin(group[fit], group[hold]).any()
        honest[inner == k] = teacher_predictions(views, y, fit, hold)
    stack = LogisticRegression(C=.30, max_iter=400).fit(opinion_features(honest, strata[train]), y[train])
    target = np.union1d(query, pool)
    teacher = teacher_predictions(views, y, train, target)
    calibrated = stack.predict_proba(opinion_features(teacher, strata[target]))[:, 1]
    positions = np.searchsorted(target, pool)
    votes = teacher[positions] >= .5
    eligible = votes.any(1) & ~votes.all(1)
    average = teacher[positions].mean(1)
    selected = pool[eligible]
    stable = np.flatnonzero(~eligible)
    stable = np.random.default_rng(seed).choice(stable, min(len(stable), len(selected)), replace=False)
    pseudo_targets = ((pool[:0], average[:0]), (pool[stable], average[stable]),
                      (selected, average[eligible]), (selected, calibrated[positions][eligible]))
    result = [student(views[0], y, train, query, ix, scores, seed) for ix, scores in pseudo_targets]
    return np.column_stack((*result, calibrated[np.searchsorted(target, query)])), int(eligible.sum())


def designs(frame):
    registration, bills, cabin, booking = matrices(frame)
    views = (np.column_stack((registration, bills, cabin, booking)), bills,
             np.column_stack((registration, cabin)), booking)
    fees = frame[FEES]
    strata = np.column_stack((fees.gt(0).any(axis=1), fees.isna().any(axis=1),
                             frame.CryoSleep.eq(True), frame.CryoSleep.isna(),
                             frame.PassengerId.str[:4].duplicated(keep=False))).astype(float)
    return views, strata


def run():
    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{name}.csv') for name in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    np.testing.assert_array_equal(frame.Transported.iloc[:n], y)
    group = frame.PassengerId.str[:4].to_numpy()
    views, strata = designs(frame)
    early = ~np.isin(group[:n], np.unique(group[:n][later]))
    test = np.arange(n, len(ids))
    orders = np.unique(group[:n])
    chronological = np.searchsorted([p[-1] for p in np.array_split(orders, 4)[:-1]], group[:n], side='left')
    splits = (allocation(group[:n], 14633, 4), allocation(group[:n], 28163, 4), chronological)
    cohorts = {'all': known, 'common': known & common[:n], 'persistent': known & persistent[:n], 'later': later}

    def measure(flag):
        return {k: count(flag[:n], mask, y != parent[:n]) for k, mask in cohorts.items()} | {'test': int(flag[n:].sum())}

    OUT.mkdir(exist_ok=True)
    arrays, results, policies = {}, {}, []
    for split, folds in enumerate(splits):
        p = np.empty((len(ids), len(MODELS)))
        disputed = []
        for k in range(5):
            heldout = folds == k
            train = np.flatnonzero(early & ~heldout)
            query = np.flatnonzero(heldout) if k < 4 else test
            pool = np.union1d(test, query)
            p[query], selected = fit_fold(views, strata, group, y, train, query, pool, 19361 + 11 * split + k)
            disputed.append(selected)
            print(split, k, selected, flush=True)
        assert np.isfinite(p).all()
        native, agreement, mean, distilled, teacher = (p >= .5).T
        candidates = dict(
            independent=distilled != parent,
            incremental=(native == parent) & (distilled != parent),
            calibration_specific=(native == parent) & (mean == parent) & (agreement == parent) & (distilled != parent),
            confirmed=(native == parent) & (agreement == parent) & (distilled != parent) & (teacher != parent),
        )
        results[str(split)] = dict(correct=dict(zip(MODELS, ((p[:n][known] >= .5) == y[known, None]).sum(0).tolist())),
                                   disputed_pool_sizes=disputed, transfers={k: measure(v) for k, v in candidates.items()})
        arrays[f'predictions_{split}'] = p
        policies.append(candidates)
        print(split, results[str(split)]['correct'], results[str(split)]['transfers']['incremental'], flush=True)
    majority = {name: np.count_nonzero([v[name] for v in policies], axis=0) >= 2 for name in policies[0]}
    report = dict(reference=59199611, comparable=int(known.sum()), splits=results,
                  majority={name: measure(v) for name, v in majority.items()},
                  method='Four views predict on separate inner orders to learn a regularized opinion pool. '
                         'The student receives equal total weights for an equally sized agreement control '
                         'and for soft responses on disputed unlabeled passengers. Disputed policies differ '
                         'only in original teacher mean versus calibrated response. Outer orders are held '
                         'out as complete bookings, and later reserved orders contribute no training labels. '
                         'The test student uses the same early labeled pool as its controls. Validation queries '
                         'join test passengers in the unlabeled pool, with no query outcomes used in fitting.')
    np.savez_compressed(OUT / 'aligned.npz', ids=ids, y=y, parent=parent, **arrays, **majority)
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    print(report['majority'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
