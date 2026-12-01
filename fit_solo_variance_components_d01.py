"""Fit empirical Bayes residual variance components for all solo passengers."""

import json

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import expit
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec01_solo_variance_components'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/fit_solo_variance_components_d01.json'
MODELS = ('calibration', 'fixed', 'adaptive')
COMPONENTS = ('global', 'registration', 'bills', 'berth', 'registration_bills', 'registration_berth', 'bills_berth')
TAGS = ('solo-components-13579', 'solo-components-69031', 'contiguous')


def basis(views, parent, prior, train, query, seed):
    rng = np.random.default_rng(seed)
    rows = np.r_[train, query]
    sign = np.where(parent[rows], 1., -1.)
    blocks = [np.column_stack((np.ones(len(rows)), sign, prior[rows] / 3, abs(prior[rows]) / 3)) / 2]
    normalized = []
    anchors = np.arange(len(train))
    for x in views:
        z = ((x[rows] - x[train].mean(0)) / x[train].std(0).clip(.20)).clip(-5, 5)
        a = rng.choice(anchors, len(anchors), replace=True)
        b = rng.choice(anchors, len(anchors), replace=True)
        scale = np.median(np.linalg.norm(z[a] - z[b], axis=1)[np.any(z[a] != z[b], axis=1)])
        normalized.append(z / max(.5, float(scale)))

    # Use the same local and broad length scales for every view coalition.
    for fields in ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2)):
        z = np.column_stack([normalized[i] for i in fields]) / np.sqrt(len(fields))
        reference = z[rng.choice(anchors, 20, replace=False)]
        distances = cdist(z, reference, 'sqeuclidean')
        local, broad = [np.exp(-distances / (2 * scale**2)) for scale in (.60, 1.7)]
        design = np.column_stack((local, broad))
        design -= design[:len(train)].mean(0)
        energy = np.sqrt(np.square(design[:len(train)]).sum(1).mean())
        blocks.append(design / max(energy, .15))
    return blocks


def posterior(train, query, offset, ask_offset, truth, indices, adaptive):
    # Jaakkola-Jordan's quadratic lower bound reduces each step to a Gaussian posterior update.
    width = train.shape[1]
    initial_prior = np.where(indices == 0, 1., .80) ** 2
    variance = initial_prior.copy()
    y = truth.astype(float) - .5
    curvature = np.full(len(train), .20)
    steps = 32 if adaptive else 20
    for iteration in range(steps):
        gram = train.T @ (curvature[:, None] * train)
        gram.flat[::width + 1] += 1 / variance
        factor, _ = cho_factor(gram, lower=True, check_finite=False)
        mean = cho_solve((factor, True), train.T @ (y - curvature * offset), check_finite=False)
        z = solve_triangular(factor, train.T, lower=True, check_finite=False)
        second_moment = np.square(offset + train @ mean) + np.square(z).sum(0)
        argument = np.sqrt(second_moment.clip(1.e-10))
        curvature = np.tanh(argument / 2) / (2 * argument)
        if adaptive and iteration < steps - 4:
            cov = solve_triangular(factor, np.eye(width), lower=True, check_finite=False)
            e = np.square(mean) + np.square(cov).sum(0)
            # A weak fixed-scale contribution limits empirical Bayes collapse in small folds.
            for group in np.unique(indices)[1:]:
                mask = indices == group
                shrunk = (e[mask].sum() + .8 * initial_prior[mask][0]) / (mask.sum() + .8)
                variance[mask] = .55 * variance[mask] + .45 * np.clip(shrunk, .015, 12.)
    mean_logit = ask_offset + query @ mean
    z = solve_triangular(factor, query.T, lower=True, check_finite=False)
    spread = np.sqrt(np.square(z).sum(0))
    assert np.isfinite(mean_logit).all() and (spread > 0).all()
    return mean_logit, spread, [float(variance[indices == k].mean()) for k in np.unique(indices)]


def fit(views, parent, prior, truth, train, query, seed):
    blocks = basis(views, parent, prior, train, query, seed)
    width = len(train)
    prediction, uncertainty, learned = [], [], []
    for mode in MODELS:
        parts = blocks[:1] if mode == 'calibration' else blocks
        design = np.column_stack(parts)
        index = np.repeat(np.arange(len(parts)), [z.shape[1] for z in parts])
        value, spread, scale = posterior(design[:width], design[width:], prior[train], prior[query],
                                        truth[train], index, mode == 'adaptive')
        prediction.append(value)
        uncertainty.append(spread)
        learned.append(scale)
    return np.column_stack(prediction), np.column_stack(uncertainty), learned


def run():
    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f) for f in ('train.csv', 'test.csv')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    groups = frame.PassengerId.str[:4].astype(int).to_numpy()
    solo = ~frame.PassengerId.str[:4].duplicated(keep=False).to_numpy()
    reserved = np.isin(groups, groups[:n][later])
    early = solo[:n] & known & ~reserved[:n]
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as archive:
        np.testing.assert_array_equal(archive['ids'], ids)
        prior = np.where(parent, 1., -1.) * archive['conf'].clip(.0001, 7)
    views = matrices(frame)[:3]
    scopes = dict(all_solo=known & solo[:n], common_solo=known & common[:n] & solo[:n],
                  persistent_solo=known & persistent[:n] & solo[:n], later_solo=later & solo[:n])
    wrong = y != parent[:n]
    assert (scopes['common_solo'] & wrong).sum() == 782
    assert (scopes['persistent_solo'] & wrong).sum() == 406

    def measure(action):
        return {key: count(action[:n], zone, wrong) for key, zone in scopes.items()} | {'test': int(action[n:].sum())}

    OUT.mkdir(exist_ok=True)
    by_split, decisions = {}, []
    test_scores = None
    for tag in TAGS:
        fold = groups * 4 // (groups.max() + 1) if tag == 'contiguous' else allocation(groups, tag, 4)
        p = np.full((len(ids), len(MODELS)), np.nan)
        sd = p.copy()
        scales = []
        for k in range(5):
            train = np.flatnonzero(early & (fold[:n] != k))
            query = np.flatnonzero(solo & ((reserved | (np.arange(len(ids)) >= n)) if k == 4
                                   else (~reserved & (np.arange(len(ids)) < n) & (fold == k))))
            assert not np.isin(groups[train], groups[query]).any()
            assert not reserved[train].any()
            p[query], sd[query], prior_scales = fit(views, parent, prior, y, train, query, 77049 + k)
            scales.append(prior_scales[-1])
        np.testing.assert_array_equal(np.isfinite(p).all(1), solo)
        if test_scores is None:
            test_scores = p[n:].copy()
        else:
            np.testing.assert_array_equal(test_scores, p[n:])
        signed = p * np.where(parent, -1., 1.)[:, None]
        calibration, fixed, adaptive = (signed > 0).T
        predictive = expit(p / np.sqrt(1 + np.pi * np.square(sd) / 8))
        actions = dict(calibration=calibration, fixed=fixed, adaptive=adaptive,
                       adaptive_only=adaptive & ~fixed & ~calibration,
                       corroborated=adaptive & fixed & ~calibration,
                       posterior_majority=(signed[:, -1] > .67449 * sd[:, -1]) & ~calibration,
                       marginal_average=(signed[:, 1:].mean(1) > 0) & ~calibration)
        decisions.append(actions)
        keep = scopes['all_solo']
        metrics = dict(correct=dict(zip(MODELS, ((p[:n][keep] >= 0) == y[keep, None]).sum(0).tolist())),
                       brier=dict(zip(MODELS, (np.square(predictive[:n][keep] - y[keep, None])).mean(0).tolist())))
        by_split[tag] = dict(metrics=metrics, scales=scales, decisions={name: measure(v) for name, v in actions.items()})
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, parent=parent, scores=p, spread=sd, **actions)
        print(tag, metrics['correct'], by_split[tag]['decisions']['corroborated'], flush=True)
    repeated = {name: np.count_nonzero([v[name] for v in decisions], axis=0) >= 2 for name in decisions[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    report = dict(reference=59199611, components=COMPONENTS, splits=by_split,
                  repeated={name: measure(v) for name, v in repeated.items()},
                  method='Fit solo training labels against a fixed archived signed score. Compare global '
                         'calibration, equal-prior local basis blocks, and empirical Bayes updates for '
                         'registration, spending, cabin, and their pairwise interactions. Approximate '
                         'coefficient uncertainty with a Gaussian variational posterior. Use the same '
                         'features and training-labelled bookings in both local fits. Exclude later bookings '
                         'from all training, and query all solo passengers without Name. Each split uses the '
                         'same complete early training fit for the test rows and reserved later bookings.')
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    print(report['repeated'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
