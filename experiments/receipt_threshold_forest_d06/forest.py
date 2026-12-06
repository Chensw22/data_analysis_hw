"""Estimate context-specific monotone response curves from current-status observations."""

from itertools import combinations

import numpy as np
from scipy.optimize import brentq, isotonic_regression
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesRegressor

BINS = 12


def cdf(count, yes, prior, weight):
    pooled = (yes + weight * prior) / (count + weight)
    return isotonic_regression(pooled, weights=count + weight).x


def log_suffix(odds, positives):
    n = len(odds)
    z = np.full((n + 1, positives + 1), -np.inf)
    z[:, 0] = 0
    for i in range(n - 1, -1, -1):
        end = min(n - i, positives)
        z[i, 1 : end + 1] = np.logaddexp(
            z[i + 1, 1 : end + 1], odds[i] + z[i + 1, :end]
        )
    return z


def conditional_draw(odds, positives, rng):
    n = len(odds)
    if positives > n // 2:
        return ~conditional_draw(-odds, n - positives, rng)
    out = np.zeros(n, bool)
    if positives == 0:
        return out
    z = log_suffix(odds, positives)
    k = positives
    for i, u in enumerate(rng.random(n)):
        if np.log(max(u, 1e-300)) < odds[i] + z[i + 1, k - 1] - z[i, k]:
            out[i] = True
            k -= 1
            if k == 0:
                break
    assert out.sum() == positives
    return out


def leaf_curves(base, bins, labels, rng):
    eta = logit(base)
    count = np.bincount(bins, minlength=BINS)
    successes = int(labels.sum())

    def derivative(offset):
        return count @ expit(eta + offset) - successes + 2 * offset

    mu = expit(eta + brentq(derivative, -32, 32))
    sham = conditional_draw(eta[bins], successes, rng)
    observed = np.bincount(bins, weights=labels, minlength=BINS)
    simulated = np.bincount(bins, weights=sham, minlength=BINS)
    return np.stack([mu, cdf(count, observed, mu, 4.0), cdf(count, simulated, mu, 4.0)])


def forest_leaves(x, obs, residual, discover, estimate, q, seed):
    pos = (obs + 0.5) / BINS * 2 - 1
    target = np.column_stack([residual, residual * pos, residual * (pos**2 - 1 / 3)])
    target /= target.std(0).clip(0.01)
    forest = ExtraTreesRegressor(
        n_estimators=48,
        min_samples_leaf=40,
        max_features=0.8,
        n_jobs=1,
        random_state=seed,
    )
    forest.fit(x[discover], target)
    return forest.apply(x[estimate]).T, forest.apply(x[q]).T


def forecast(x, balance, y, discover, estimate, q, seed):
    cuts = np.quantile(balance[discover], np.arange(1, BINS) / BINS)
    assert np.all(np.diff(cuts) > 0)
    ix = np.searchsorted(cuts, balance)
    obs = ix[discover]
    n = np.bincount(obs, minlength=BINS)
    yes = np.bincount(obs, weights=y[discover], minlength=BINS)
    base = cdf(n, yes, 0.5, 2)
    train_leaves, query_leaves = forest_leaves(x, obs, y[discover] - base[obs], discover, estimate, q, seed)
    out = np.zeros((3, len(q)))
    root = leaf_curves(
        base, ix[estimate], y[estimate], np.random.default_rng(seed + 177)
    )
    for tr, qr, rng in zip(
        train_leaves,
        query_leaves,
        [np.random.default_rng(seed + 61 * j) for j in range(len(train_leaves))],
        strict=True,
    ):
        for node in np.unique(qr):
            a = estimate[tr == node]
            curve = leaf_curves(base, ix[a], y[a], rng) if len(a) else root
            m = qr == node
            out[:, m] += curve[:, ix[q[m]]]
    return out / len(train_leaves)


def verify():
    from scipy.special import logsumexp

    eta = np.array([-2.2, -0.45, 0.14, 0.77, 1.5])
    for k in range(len(eta) + 1):
        z = log_suffix(eta, k)
        exact = logsumexp(
            [sum(eta[j] for j in rows) for rows in combinations(range(len(eta)), k)]
        )
        np.testing.assert_allclose(z[0, k], exact, atol=1e-12)
        rng = np.random.default_rng(771)
        samples = np.stack([conditional_draw(eta, k, rng) for _ in range(400)])
        np.testing.assert_array_equal(samples.sum(1), np.full(len(samples), k))
    low = np.linspace(0.1, 0.9, BINS)
    for y in [np.zeros(15), np.ones(15), np.arange(15) % 2]:
        curves = leaf_curves(low, np.arange(15) % BINS, y, np.random.default_rng(881))
        assert (
            (np.diff(curves, axis=1) >= -1e-13).all()
            and (curves > 0).all()
            and (curves < 1).all()
        )
