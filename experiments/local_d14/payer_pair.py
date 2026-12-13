"""Check whether ordering two complete Earth bills adds information beyond amount alone."""

import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.local_d14.roster_contrasts import (
    load,
    profiles,
    FEES,
    CACHE,
    REPORT,
    sha256,
    odds,
    signals,
    score,
    evaluate,
    export,
)

PARENT = CACHE / "roster_contrasts.npz"
KEYS = ("mixed", "aligned", "third")
PENALTY = 16


def parent(path=PARENT):
    x, y, g, ids, refs, common, blocks = load()
    with np.load(path) as cache:
        for k, a in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(cache[k], a)
        for k, col in zip(KEYS, ("chosen", "aligned", "third")):
            refs[k] = cache[col]
    return x, y, g, ids, refs, common, blocks


def pairs(g, pay, total):
    i = np.flatnonzero(pay)
    i = i[np.bincount(g[i])[g[i]] == 2]
    a, b = i[np.argsort(g[i], kind="stable")].reshape(-1, 2).T
    np.testing.assert_array_equal(g[a], g[b])
    ok = np.isfinite(total[a] + total[b]) & (total[a] != total[b])
    return a[ok], b[ok]


def direction(total, a, b):
    z = np.zeros(len(total))
    z[a] = np.sign(total[a] - total[b])
    z[b] = -z[a]
    return z


def draw_counts(z, ix, y, g, refs, blocks, expected, penalty):
    inv = np.full(len(g), -1)
    inv[ix] = np.arange(len(ix))
    short = []
    for key, t, q, grad, w in blocks:
        keep = inv[t] >= 0
        short.append((key, inv[t[keep]], inv[q][inv[q] >= 0], grad[keep], w[keep]))
    deltas, _ = signals(z, short, len(ix), penalty)
    hits = {}
    for k in KEYS:
        eta = odds(refs[k][ix])
        revised = eta + deltas[k]
        diff = ((revised >= 0) == y[ix]).sum(1) - ((eta >= 0) == y[ix]).sum()
        sign = np.where(y[ix], -1, 1)
        gain = np.logaddexp(0, sign * eta).sum() - np.logaddexp(0, sign * revised).sum(1)
        rows = np.c_[diff, np.round(gain, 3)]
        np.testing.assert_array_equal(rows[0], expected[k])
        hits[k] = rows[1:] >= rows[0]
    hits["all_three"] = np.logical_and.reduce(list(hits.values()))
    return {k: v.sum(0).tolist() for k, v in hits.items()}


def controls(total, a, b, y, g, refs, blocks, expected):
    # Keep the eligible passengers fixed. All synthetic pairings depend only on
    # their unlabeled bills, booking and registration order.
    n = len(y)
    np.testing.assert_array_equal(a < n, b < n)
    a, b = a[a < n], b[b < n]
    ix = np.r_[a, b]
    seed = 20261223
    rng = np.random.default_rng(seed)
    draws = 2000
    raw = np.sign(total[a] - total[b])
    flip = rng.choice([-1, 1], (draws, len(a)))
    flip[0] = raw
    order = rng.permuted(np.broadcast_to(np.arange(len(b)), flip.shape), axis=1)
    partner = np.empty_like(order)
    row = np.arange(draws)[:, None]
    partner[row, order] = np.roll(order, 1, axis=1)
    assert not (g[b[partner]] == g[a]).any()
    partner[0] = np.arange(len(b))
    left = np.sign(total[a] - total[b[partner]])
    right = np.empty_like(left)
    right[row, partner] = -left
    result = dict(seed=seed, repeats=draws - 1, fields=["net", "log_gain"])
    for mode, z in (("random_sign", np.c_[flip, -flip]), ("cross_booking", np.c_[left, right])):
        result[mode] = draw_counts(z, ix, y, g, refs, blocks, expected, PENALTY)
    return result


def save(name, ids, y, g, refs, z, shift, report, keys=KEYS):
    n = len(y)
    out = {}
    for k in keys:
        p = expit(odds(refs[k]) + np.r_[shift[0][k], shift[1]])
        np.testing.assert_array_equal(p[z == 0] >= 0.5, refs[k][z == 0] >= 0.5)
        if out:
            np.testing.assert_allclose(p[n:], out["chosen"][n:], rtol=0, atol=1e-12)
        out["chosen" if k == "mixed" else k] = p
    report["test"] = export(name, ids[n:], out["chosen"][n:], refs["legacy"][n:] >= 0.5)
    np.savez_compressed(CACHE / f"{name}.npz", ids=ids, group=g, y=y, **out)
    (REPORT / f"{name}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def run():
    x, y, g, ids, refs, common, blocks = parent()
    n = len(y)
    c = profiles(x, g)[0]
    total = x.TotalPaid.to_numpy(float)
    np.testing.assert_array_equal(x[FEES].to_numpy(float).sum(axis=1), total)
    pay = c < 2
    a, b = pairs(g, pay, total)
    z = direction(total, a, b)
    hi, lo = np.flatnonzero(z[:n] > 0), np.flatnonzero(z[:n] < 0)
    np.testing.assert_array_equal(g[hi], g[lo])
    shift = signals(z, blocks, n, PENALTY)
    check = score(y, refs, shift)
    # Compare to the expected sign when the second payer is drawn at random.
    idx = np.flatnonzero(z)
    pool = np.sort(total[idx])
    rank = np.zeros(len(z))
    rank[idx] = (
        np.searchsorted(pool, total[idx]) + np.searchsorted(pool, total[idx], side="right") - len(pool)
    ) / (len(pool) - 1)
    partial = x[FEES].sum(axis=1).to_numpy(float)
    controls_z = dict(
        marginal_rank=rank,
        two_passengers=z * x.BookingSize.eq(2).to_numpy(),
        extra_passengers=z * x.BookingSize.gt(2).to_numpy(),
        incomplete_as_zero=direction(partial, *pairs(g, pay, partial)),
        other_planets=direction(total, *pairs(g, (c == 2) | (c == 3), total)),
    )
    report = dict(
        method="Among orders with exactly two Earth payers, require both bills complete and unequal. Use opposite log-odds shifts, +beta for the larger total. Fit beta on inner CatBoost residuals of the outer training bookings with penalty 16.",
        source_sha256=sha256(PARENT),
        limits="Exploratory screen after comparing amounts, other spending summaries, ages, positions and subgroup definitions. All partitions reuse outcomes. The controls condition on the chosen rule. Legacy covers 8,532 passengers. The alternate parent covers all 8,693. Local only.",
        pairs=dict(
            train=len(hi),
            test=int((a >= n).sum()),
            only_higher=int((y[hi] > y[lo]).sum()),
            only_lower=int((y[hi] < y[lo]).sum()),
        ),
        fit=float(shift[1].max()),
        validation=evaluate(y, g, refs, common, shift),
        sensitivity={str(p): score(y, refs, signals(z, blocks, n, p)) for p in [4, 8, 16, 24, 32]},
        comparison={k: score(y, refs, signals(v, blocks, n, PENALTY)) for k, v in controls_z.items()},
        randomization=controls(total, a, b, y, g, refs, blocks, check),
    )
    save("payer_pair", ids, y, g, refs, z, shift, report)
    print(check, report["pairs"], report["randomization"], report["test"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
