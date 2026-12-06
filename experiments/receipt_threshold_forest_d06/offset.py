"""Estimate the conditional spending response remaining after an individual risk forecast."""

from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.optimize import brentq, isotonic_regression
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.receipt_index_directions_d05.run import teacher
from experiments.receipt_threshold_forest_d06.forest import BINS, cdf, conditional_draw, forest_leaves
from experiments.receipt_threshold_forest_d06.run import fold, main

OUT = ROOT / "artifacts/receipt_threshold_offset_d06"


def monotone_step(typical, g, h):
    weight = h + 2
    projected = isotonic_regression(typical + g / weight, weights=weight).x
    return projected - typical


def leaf_offsets(eta, ix, y, prior, rng):
    def score(intercept):
        return expit(eta + intercept).sum() - y.sum() + 2 * intercept

    intercept = brentq(score, -32, 32)
    mu = expit(eta + intercept)
    nobs = np.bincount(ix, minlength=BINS)
    fitted = np.bincount(ix, weights=mu, minlength=BINS)
    typical = logit(cdf(nobs, fitted, expit(logit(prior) + intercept), 4))
    h = np.bincount(ix, weights=mu * (1 - mu), minlength=BINS)
    sham = conditional_draw(eta, int(y.sum()), rng)
    updates = np.zeros((3, BINS))
    for j, outcomes in enumerate((y, sham), 1):
        g = np.bincount(ix, weights=outcomes - mu, minlength=BINS)
        updates[j] = monotone_step(typical, g, h)
    return intercept + updates


def forecast(x, balance, y, discover, estimate, q, seed, *, eta):
    cuts = np.quantile(balance[discover], np.arange(1, BINS) / BINS)
    assert np.all(np.diff(cuts) > 0)
    ix = np.searchsorted(cuts, balance)
    bins = ix[discover]
    mu = expit(eta[discover])
    count = np.bincount(bins, minlength=BINS)
    prior = cdf(count, np.bincount(bins, weights=mu, minlength=BINS), 0.5, 2)
    train_leaves, query_leaves = forest_leaves(x, bins, y[discover] - mu, discover, estimate, q, seed)
    root = leaf_offsets(eta[estimate], ix[estimate], y[estimate], prior, np.random.default_rng(seed + 177))
    result = np.zeros((3, len(q)))
    for j, (tr, qr) in enumerate(zip(train_leaves, query_leaves, strict=True)):
        rng = np.random.default_rng(seed + 61 * j)
        for node in np.unique(qr):
            a = estimate[tr == node]
            offset = leaf_offsets(eta[a], ix[a], y[a], prior, rng) if len(a) else root
            hit = qr == node
            result[:, hit] += expit(eta[q[hit]] + offset[:, ix[q[hit]]])
    return result / len(train_leaves)


def prepare(tag, ids, t, q):
    scores, sources = teacher(tag, ids, t, q)
    assert scores.shape == (len(t) + len(q),) and np.all((scores > 0) & (scores < 1))
    eta = np.full(len(ids), np.nan)
    eta[np.r_[t, q]] = logit(scores)
    return partial(forecast, eta=eta), {"teacher_sources": sources}


def verify_step():
    typical = np.linspace(-1.5, 1.5, BINS)
    h = np.arange(BINS) + 1.0
    np.testing.assert_allclose(monotone_step(typical, np.zeros(BINS), h), 0)
    g = np.random.default_rng(7018).normal(0, 14, BINS)
    solution = typical + monotone_step(typical, g, h)
    assert np.all(np.diff(solution) >= -1e-12)
    grad = (h + 2) * (solution - typical) - g
    multipliers = -np.cumsum(grad)
    assert abs(multipliers[-1]) < 1e-10 and np.min(multipliers) >= -1e-10
    np.testing.assert_allclose(multipliers[:-1] * np.diff(solution), 0, atol=1e-10)


if __name__ == "__main__":
    verify_step()
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main(partial(fold, output=OUT, prepare=prepare), ROOT / "reports" / OUT.name, "rank_first_receipt_threshold_offset")
