"""Test booking-held, conditional second-moment directions for full-roster error repair."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, count
from blind_neural_kernel_benchmark_d01 import allocation
from paired_view_interactions_n28 import matrices
from route_archived_corrections_on_later_bookings_d02 import OUT as BANK
from scored_missing_receipts_d01 import load


ROOT = Path(__file__).resolve().parent
OUT = ART / 'dec02_conditional_covariance_projections'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/learn_conditional_covariance_projections_d02.json'
TAGS = ('conditional-covariance-39569', 'conditional-covariance-69877', 'contiguous')
MODES = ('linear', 'principal_components', 'permuted_error', 'supervised_error')
CUTS = (.35, .8, 1.5, 3.)


def normalize(a, train):
    return ((a - a[train].mean(0)) / a[train].std(0).clip(.15)).clip(-6., 6.)


def second_moment(x):
    centered = x - x.mean(0)
    return centered.T @ centered / len(x)


def confidence_strata(prior):
    return (1 + len(CUTS)) * (prior >= 0) + np.digitize(abs(prior), CUTS)


def conditional_contrast(white, strata, failed):
    """Compare error vs correct covariance within predicted class and margin slices."""
    width = white.shape[1]
    operator = np.zeros((width, width))
    mass = 0.
    for cell in np.unique(strata):
        included = cell == strata
        error = white[included & failed]
        correct = white[included & ~failed]
        if min(len(error), len(correct)) < 14:
            continue
        weight = len(error) * len(correct) / (len(error) + len(correct))
        contrast = second_moment(error) - second_moment(correct)
        operator += weight * (contrast @ contrast)
        mass += weight
    if not mass:
        raise ValueError('Insufficient class- and margin-matched rows to learn a contrast')
    return operator / mass


def project_views(views, train, strata, failed, shuffled):
    projections = {mode: [] for mode in MODES[1:]}
    for view, rank in zip(views, (4, 5, 4, 4, 8), strict=True):
        x = view - view[train].mean(0)
        eigenvalues, axes = np.linalg.eigh(second_moment(x[train]))
        inverse_root = (axes / np.sqrt(eigenvalues.clip(0.) + .25)) @ axes.T
        white = x @ inverse_root
        projections['principal_components'].append(x @ axes[:, -rank:])
        for mode, outcome in (('permuted_error', shuffled), ('supervised_error', failed)):
            operator = conditional_contrast(white[train], strata, outcome)
            _, vectors = np.linalg.eigh(operator)
            projections[mode].append(white @ vectors[:, -rank:])
    return {mode: normalize(np.column_stack(values), train) for mode, values in projections.items()}


def fit(features, offset, y, train, query, penalty):
    design = features[train]
    outcome = y[train]
    prior = offset[train]

    def objective(coef):
        score = prior + design @ coef
        loss = np.logaddexp(0, score) - outcome * score
        regularizer = penalty * coef
        return loss.sum() + .5 * (coef @ regularizer), design.T @ (expit(score) - outcome) + regularizer

    solved = minimize(objective, np.zeros(features.shape[1]), jac=True, method='L-BFGS-B',
                      options={'maxiter': 600, 'ftol': 1.e-10, 'gtol': 1.e-6})
    if not solved.success:
        raise RuntimeError(solved.message)
    return offset[query] + features[query] @ solved.x


def fit_fold(views, prior, y, train, query, key):
    rng = np.random.default_rng(key)
    strata = confidence_strata(prior[train])
    failed = (prior[train] >= 0) != y[train]
    shuffled = failed.copy()
    for cell in np.unique(strata):
        rows = np.flatnonzero(strata == cell)
        shuffled[rows] = rng.permutation(failed[rows])
    output = {}
    views = [normalize(a, train) for a in views]
    all_fields = np.column_stack(views)
    projections = project_views([*views, all_fields], train, strata, failed, shuffled)
    prior_abs = np.abs(prior)[:, None]
    prior_basis = np.column_stack((prior, prior_abs, np.maximum(0, prior_abs - [.6, 1.5, 3.])))
    fields = np.column_stack((all_fields, np.tanh(prior[:, None]) * all_fields, prior_basis))
    base = np.column_stack((np.ones(len(prior)), normalize(fields, train)))
    penalty = np.r_[2., np.full(base.shape[1] - 1, 65.)]
    for mode in MODES:
        if mode == 'linear':
            output[mode] = fit(base, prior, y, train, query, penalty)
            continue
        z = projections[mode]
        # Project both tails and allow each direction to have a different effect by anchor sign.
        wings = np.maximum(abs(z) - .60, 0.)
        expanded = np.column_stack((z, wings, wings * np.tanh(prior[:, None])))
        design = np.column_stack((base, normalize(expanded, train)))
        weights = np.r_[penalty, np.full(expanded.shape[1], 130.)]
        output[mode] = fit(design, prior, y, train, query, weights)
    return np.column_stack([output[name] for name in MODES]), int((failed != shuffled).sum())


def run():
    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{part}.csv', usecols=lambda field: field != 'Name')
                       for part in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n])
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    early = known & ~np.isin(group[:n], group[:n][later])
    views = matrices(frame)
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as previous:
        np.testing.assert_array_equal(previous['ids'], ids)
        prior = np.where(parent, 1., -1.) * previous['conf'].clip(.0001, 7.)
    with np.load(BANK / 'actions.npz') as previous:
        for field, value in (('ids', ids), ('y', y), ('parent', parent)):
            np.testing.assert_array_equal(previous[field], value)
        untouched = ~previous['full'].any(1)
    wrong = y != parent[:n]
    uncovered = persistent[:n] & untouched[:n]
    scopes = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=later,
                  uncovered_persistent=known & uncovered, later_uncovered_persistent=later & uncovered)
    assert (wrong & scopes['uncovered_persistent']).sum() == 482

    def measure(flag):
        return {key: count(flag[:n], scope, wrong) for key, scope in scopes.items()} | {'test': int(flag[n:].sum())}

    OUT.mkdir(exist_ok=True)
    results, actions = {}, []
    for i, tag in enumerate(TAGS):
        fold = group[:n] * 4 // (group.max() + 1) if tag == 'contiguous' else allocation(group[:n], tag, 4)
        scores = np.full((len(ids), len(MODES)), np.nan)
        shuffled_counts = []
        for k in range(5):
            train = np.flatnonzero(early & (fold != k))
            query = np.flatnonzero(fold == k) if k < 4 else np.arange(n, len(ids))
            assert not np.isin(group[train], group[query]).any()
            assert not later[train].any()
            scores[query], reshuffled = fit_fold(views, prior, y, train, query, 19253 + 41 * i + k)
            shuffled_counts.append(reshuffled)
        assert np.isfinite(scores).all()
        flips = (scores >= 0) != parent[:, None]
        linear, principal, placebo, supervised = flips.T
        only = supervised & ~linear & ~principal & ~placebo
        actions.append(dict(zip(MODES, flips.T, strict=True)) | {'supervised_only': only})
        scores_known, labels = scores[:n][known], y[known, None]
        results[tag] = dict(correct=dict(zip(MODES, ((scores_known >= 0) == labels).sum(0).tolist(), strict=True)),
                            log_loss=dict(zip(MODES, (np.logaddexp(0, scores_known) - labels * scores_known).mean(0).tolist(), strict=True)),
                            moves={mode: measure(flag) for mode, flag in actions[-1].items()}, shuffled_outcomes=shuffled_counts)
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, parent=parent, early=early, fold=fold, logits=scores)
        print(tag, results[tag]['correct'], results[tag]['moves']['supervised_only'], flush=True)
    repeated = {mode: np.count_nonzero([action[mode] for action in actions], axis=0) >= 2 for mode in actions[0]}
    measured = {mode: measure(flag) for mode, flag in repeated.items()}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    report = dict(reference=59199611, training_bookings=int(len(np.unique(group[:n][early]))),
                  late_bookings=int(len(np.unique(group[:n][later]))), baseline_correct=int((known & ~wrong).sum()),
                  scope_rows={key: int(scope.sum()) for key, scope in scopes.items()},
                  scope_errors={key: int((scope & wrong).sum()) for key, scope in scopes.items()},
                  splits=results, repeated=measured,
                  method='Fit fixed-offset ridge logistic regression to all available early passengers in each fold. '
                         'Its added supervised basis uses the leading eigendirections of the weighted squares of covariance '
                         'contrasts between baseline errors and correct answers, within anchor class and margin strata. '
                         'Fit bases separately on each information view and once on all concatenated fields. '
                         'Use train-booking-only scaling and covariance estimates. Apply equal-width expansions to PCA and the '
                         'permuted-error basis. Permutation preserves the error count in every anchor class and margin stratum. '
                         'Whole bookings and all late labels are excluded from supervised fitting. The scored anchor and archived '
                         'uncovered cohort are historical choices based on earlier local experiments.')
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    print('Repeated', measured, flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
