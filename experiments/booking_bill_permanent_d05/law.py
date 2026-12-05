"""Exact positive-matrix permanents and their edge marginals for bookings of up to eight."""

from functools import lru_cache
from itertools import permutations
import numpy as np
from scipy.special import logsumexp, softmax


@lru_cache(None)
def transitions(n):
    levels = [np.array([s for s in range(1 << n) if s.bit_count() == k]) for k in range(n + 1)]
    edges = []
    for k, target in enumerate(levels[1:]):
        cols = np.array([[j for j in range(n) if s & (1 << j)] for s in target])
        previous = np.searchsorted(levels[k], target[:, None] ^ (1 << cols))
        edges.append((cols, previous))
    return edges


def log_partition(score, derivative=False):
    # At step k, a state records exactly the occupied k columns.
    n = score.shape[-1]
    shape = score.shape[:-2]
    assert score.shape[-2:] == (n, n)
    v = np.zeros((*shape, 1))
    levels = [v]
    edges = transitions(n)
    for i, (cols, prev) in enumerate(edges):
        v = logsumexp(v[..., prev] + score[..., i, cols], axis=-1)
        levels.append(v)
    if not derivative:
        return v[..., 0]
    # Reverse-mode derivative of log permanent is a doubly stochastic assignment matrix.
    sensitivity = np.ones_like(v)
    grad = np.zeros_like(score)
    for i in reversed(range(n)):
        cols, prev = edges[i]
        back = sensitivity[..., None] * np.exp(
            levels[i][..., prev] + score[..., i, cols] - levels[i + 1][..., None]
        )
        lower = np.zeros_like(levels[i])
        for j in range(n):
            at, which = np.nonzero(cols == j)
            grad[..., i, j] = back[..., at, which].sum(-1)
            lower[..., prev[at, which]] += back[..., at, which]
        sensitivity = lower
    return v[..., 0], grad


def checks():
    rng = np.random.default_rng(126)
    worst = 0.0
    for n in (2, 3, 4, 5):
        x = rng.normal(size=(3, n, n))
        perms = np.asarray(list(permutations(range(n))))
        value, grad = log_partition(x, True)
        logs = x[:, np.arange(n), perms].sum(-1)
        np.testing.assert_allclose(value, logsumexp(logs, axis=1), atol=1e-12)
        expected = np.einsum("bp,pij->bij", softmax(logs, axis=1), np.eye(n)[perms])
        np.testing.assert_allclose(grad, expected, atol=1e-12)
        worst = max(worst, float(np.max(abs(grad - expected))))
    return worst
