"""Exact conditional inclusion probabilities for small binary lists with a known count."""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
import numpy as np
from scipy.special import expit, logsumexp, softmax


@lru_cache(maxsize=None)
def states(n, k):
    patterns = np.zeros((len(list(combinations(range(n), k))), n))
    for row, subset in enumerate(combinations(range(n), k)):
        patterns[row, list(subset)] = 1.
    return patterns


class ListObjective:
    def __init__(self, lists, target):
        self.target = np.array(target, dtype=float)
        buckets = defaultdict(list)
        for rows in lists:
            n, k = len(rows), int(self.target[rows].sum())
            if 0 < k < n:
                buckets[n, k].append(rows)
        self.blocks = [(np.stack(v), states(n, k), k) for (n, k), v in buckets.items()]
        self.group_count = sum(len(ix) for ix, _, _ in self.blocks)
        self.row_count = sum(ix.size for ix, _, _ in self.blocks)

    def gradient(self, logits, arm):
        y = self.target
        if arm == "point":
            return expit(logits) - y
        g = np.zeros_like(logits)
        for ix, patterns, k in self.blocks:
            z = logits[ix]
            if arm == "softmax":
                expected = k * softmax(z, axis=1)
            else:
                expected = softmax(z @ patterns.T, axis=1) @ patterns
            g[ix] = expected - y[ix]
        return g

    def nll(self, logits):
        total = 0.
        for ix, patterns, _ in self.blocks:
            z = logits[ix]
            total += (logsumexp(z @ patterns.T, axis=1) - (z*self.target[ix]).sum(axis=1)).sum()
        return float(total)


def self_check():
    rng = np.random.default_rng(86017)
    max_error = 0.
    for n in range(2, 9):
        for k in range(1, n):
            z = rng.normal(0, 2, n)
            y = np.arange(n) < k
            obj = ListObjective([np.arange(n)], y)
            g = obj.gradient(z, "exact")
            deriv = np.array([(obj.nll(z+dx)-obj.nll(z-dx))/2e-5 for dx in np.eye(n)*1e-5])
            max_error = max(max_error, float(np.max(abs(deriv-g))))
            np.testing.assert_allclose(g, deriv, atol=3e-9, rtol=1e-7)
            # Independent elementary-symmetric polynomial calculation, no enumerated masks.
            weights = np.exp(z)
            poly = np.array([1.])
            for w in weights:
                poly = np.convolve(poly, [1., w])
            np.testing.assert_allclose(obj.nll(z), np.log(poly[k])-z@y, atol=2e-13)
            independent = []
            for i, w in enumerate(weights):
                others = np.array([1.])
                for j, v in enumerate(weights):
                    if j != i:
                        others = np.convolve(others, [1., v])
                independent.append(w*others[k-1]/poly[k])
            np.testing.assert_allclose(g+y, independent, atol=2e-13)
            np.testing.assert_allclose((g+y).sum(), k, atol=2e-13)
            np.testing.assert_allclose(obj.nll(z+19), obj.nll(z), atol=2e-13)
    return max_error
