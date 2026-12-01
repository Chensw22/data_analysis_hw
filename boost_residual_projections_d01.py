"""Fit supervised oblique coordinates to successive residuals across the whole manifest."""
import json

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.special import expit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec01_boost_residual_projections'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/boost_residual_projections_d01.json'
TAGS = ('oblique-47119', 'oblique-69061', 'contiguous')
MODES = ('axis_aligned', 'fixed_label_axis', 'adaptive_residual_axis')
STAGES = (40, 28, 28, 28)


def projections(views, contexts, train, query, error, variance):
    covariance_weights = variance.clip(.04)
    results = []
    for view in views:
        standardized = ((view - view[train].mean(0)) / view[train].std(0).clip(.15)).clip(-5, 5)
        x = standardized[train]
        z = standardized[query]
        penalty = np.eye(x.shape[1]) * 24
        rhs = x.T @ error
        normal = x.T @ (covariance_weights[:, None] * x)
        global_direction = solve(normal + penalty, rhs, assume_a='pos')
        projection = np.empty(len(query))
        for c in np.unique(contexts):
            use = contexts[train] == c
            interest = contexts[query] == c
            a = x[use]
            # Shrink context-specific Newton directions toward the trained full-view direction.
            direction = solve(a.T @ (covariance_weights[use, None] * a) + penalty,
                              a.T @ error[use] + penalty @ global_direction, assume_a='pos')
            projection[interest] = z[interest] @ direction
        results.extend((z @ global_direction, projection))
    return np.column_stack(results)


def train_scores(views, contexts, group, truth, train, query):
    assert not np.isin(group[train], group[query]).any()
    raw = np.column_stack(views)
    dense = tuple(np.vstack((x[train], x[query])) for x in views)
    contexts = contexts[np.r_[train, query]]
    n = len(train)
    it = np.arange(n)
    iq = np.arange(n, len(contexts))
    ask = np.r_[it, iq]
    x = np.vstack((raw[train], raw[query]))
    y = truth[train].astype(float)
    baseline = boost().set_params(n_estimators=STAGES[0]).fit(x[it], y)
    initial = baseline.predict(x, raw_score=True)
    fixed = projections(dense, contexts, it, ask, y - y.mean(), np.full(n, y.mean() * (1-y.mean())))
    scores = []
    for mode in MODES:
        margin = initial.copy()
        for rounds in STAGES[1:]:
            design = x
            if mode == 'fixed_label_axis':
                design = np.column_stack((x, fixed))
            elif mode == 'adaptive_residual_axis':
                p = expit(margin[it])
                design = np.column_stack((x, projections(dense, contexts, it, ask, y-p, p*(1-p))))
            model = boost().set_params(n_estimators=rounds)
            model.fit(design[it], y, init_score=margin[it])
            margin += model.predict(design, raw_score=True)
        scores.append(margin[iq])
    return np.column_stack(scores)


def run():
    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f) for f in ('train.csv', 'test.csv')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.iloc[:n].Transported.to_numpy(bool))
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    spend = frame[FEES].gt(0).to_numpy()
    receipt_context = spend[:, [1, 2]].any(1).astype(int) + 2 * spend[:, [0, 3, 4]].any(1)
    views = matrices(frame)
    eligible = ~np.isin(group[:n], group[:n][later])
    wrong = y != parent[:n]
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as archive:
        np.testing.assert_array_equal(ids, archive['ids'])
        confidence = archive['conf']
    assert confidence.shape == (len(ids),) and np.isfinite(confidence).all()
    incumbent_margin = np.where(parent, 1., -1.) * np.abs(confidence)
    areas = dict(all=known, common=known & common[:n], persistent=known & persistent[:n],
                 late=known & later, mixed=known & (receipt_context[:n] == 3),
                 no_charge=known & (receipt_context[:n] == 0))

    def summary(flag):
        return {name: count(flag[:n], area, wrong) for name, area in areas.items()} | {'test': int(flag[n:].sum())}

    OUT.mkdir(exist_ok=True)
    results = {}
    reviews = []
    for tag in TAGS:
        fold = group * 4 // (group.max() + 1) if tag == 'contiguous' else allocation(group, tag, 4)
        scores = np.full((len(ids), len(MODES)), np.nan)
        for k in range(4):
            train = np.flatnonzero(eligible & (fold[:n] != k))
            held = np.flatnonzero(fold == k)
            scores[held] = train_scores(views, receipt_context, group, y, train, held)
        assert np.isfinite(scores).all()
        axis, fixed, adaptive = (scores >= 0).T
        raw, _, residual = scores.T
        move = (incumbent_margin + residual - raw >= 0) != parent
        rules = dict(axis=axis != parent, fixed=fixed != parent, adaptive=adaptive != parent,
                     adaptive_only=(adaptive != parent) & (fixed == parent) & (axis == parent),
                     transferable=(adaptive != parent) & (fixed == parent) & (axis == parent) & move,
                     axes_agree=(adaptive != parent) & (fixed != parent) & (axis == parent))
        reviews.append(rules)
        labels = y[known, None]
        selected = scores[:n][known]
        correct = ((selected >= 0) == labels).sum(0)
        log_loss = (np.logaddexp(0, selected) - labels*selected).mean(0)
        results[tag] = dict(correct=dict(zip(MODES, correct.tolist(), strict=True)),
                            log_loss=dict(zip(MODES, log_loss.tolist(), strict=True)),
                            actions={name: summary(flag) for name, flag in rules.items()})
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, fold=fold, scores=scores, **rules)
        print(tag, results[tag]['correct'], results[tag]['actions']['adaptive_only'], flush=True)
    repeated = {key: sum(r[key] for r in reviews) >= 2 for key in reviews[0]}
    results['repeated'] = {name: summary(flag) for name, flag in repeated.items()}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, baseline_correct=int((known & ~wrong).sum()),
        known=int(known.sum()), results=results, method=
        'Fit a shared axis-aligned booster, then fit three continuation stages on the same objective and '
        'tree budgets. Permit axis-aligned splits on linear combinations of each raw view learned by '
        'Newton ridge regression on stage residuals, with separate partially pooled directions by '
        'receipt context. Compare continuation on raw inputs and with fixed supervised directions learned '
        'from the same training outcomes. All three roster partitions hold out whole orders and reserve '
        'the late orders from all fits. Historical reference selection reused known labels. Report '
        'adaptive-only changes and their conservative transfer using the historical absolute margin.'),
        indent=2) + '\n')
    print(results['repeated'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
