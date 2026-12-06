"""One-dimensional fibers of 2x2x2x2 tables with fixed three-variable margins."""
from itertools import combinations
import numpy as np
from scipy.special import gammaln, softmax

BITS = ((np.arange(16)[:, None] >> np.arange(4)) & 1)
SIGN = (-1) ** BITS.sum(1)
TRIPLES = list(combinations(range(5), 3))
SAMPLES = 32


def projection(mass):
    p = np.asarray(mass, float) / np.sum(mass, axis=-1, keepdims=True)
    lo, hi = -p[..., SIGN > 0].min(-1), p[..., SIGN < 0].min(-1)
    for _ in range(52):
        mid = (lo + hi) / 2
        positive = np.log((p + mid[..., None] * SIGN).clip(1e-300)) @ SIGN > 0
        lo, hi = np.where(positive, lo, mid), np.where(positive, mid, hi)
    answer = p + ((lo + hi) / 2)[..., None] * SIGN
    for axis in range(4):
        shape = (*p.shape[:-1], 2, 2, 2, 2)
        np.testing.assert_allclose(answer.reshape(shape).sum(axis=-1-axis), p.reshape(shape).sum(axis=-1-axis), atol=1e-13)
    assert (answer > 0).all()
    return answer


def null_draws(count, rng):
    k = np.arange(-count[SIGN > 0].min(), count[SIGN < 0].min() + 1)
    states = count + k[:, None] * SIGN
    weights = softmax(-gammaln(states + 1).sum(1))
    return states[rng.choice(len(k), SAMPLES, p=weights)]


def check():
    cnt = np.arange(3, 19)
    rng = np.random.default_rng(6823)
    draws = null_draws(cnt, rng)
    p = projection(cnt)
    for ax in range(4):
        margins = draws.reshape(-1, 2, 2, 2, 2).sum(axis=ax+1)
        assert np.all(margins == cnt.reshape(2, 2, 2, 2).sum(axis=ax))
    np.testing.assert_allclose(np.log(p) @ SIGN, 0, atol=1e-10)
    np.testing.assert_allclose(projection(0.85 * p + 0.15 / 16), projection(projection(0.85 * p + 0.15 / 16)), atol=1e-13)


def predict(amount, homes, ytrain, t, q, seed):
    rng = np.random.default_rng(seed)
    lower = np.zeros(len(q))
    changes = np.zeros((1 + SAMPLES, len(q)))
    active = np.zeros(len(q), int)
    flexible = 0
    for triple in TRIPLES:
        A = amount[:, triple]
        ok = (A > 0).all(1)
        tr, ask = t[ok[t]], q[ok[q]]
        if not len(tr) or not len(ask):
            continue
        cut = np.median(A[tr], axis=0)
        bits = (A > cut) @ np.array([4, 2, 1])
        labels = 8 * ytrain[ok[t]].astype(int) + bits[tr]
        overall = np.bincount(labels, minlength=16)
        prior = .5 + 32 * projection(overall + .5)
        for home in np.unique(homes[ask]):
            target = np.flatnonzero(ok[q] & (homes[q] == home))
            cnt = np.bincount(labels[homes[tr] == home], minlength=16)
            p = np.vstack((cnt, null_draws(cnt, rng))) + prior
            pair = projection(p[0])
            flexible += int(cnt[SIGN < 0].min() + cnt[SIGN > 0].min() > 0)
            idx = bits[q[target]]
            base = np.log(pair[8+idx] / pair[idx])
            lower[target] += base
            changes[:, target] += np.log(p[:, 8+idx] / p[:, idx]) - base
            active[target] += 1
    return lower / active.clip(1), changes / active.clip(1), active, flexible
