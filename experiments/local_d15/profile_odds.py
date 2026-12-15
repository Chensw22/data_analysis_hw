"""Estimate position effects by conditioning out the intercept for each registration profile."""

import json
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from threadpoolctl import threadpool_limits
from experiments.local_d15 import cabin_transfer as ct, restored_neighbors as rn, stage_calibration as sc
from experiments.local_d15.linear_location import cv, registration, FEES

PROTOCOL = "41fc0cc6"
NAMES = ("conditional", "joint", "no_neighbors", "conditional_only", "joint_only")
FIELDS = ["HomePlanet", "Destination", "Age", "CryoSleep", "VIP", *FEES]


def design(x, g, ids):
    assert "Transported" not in x and "Name" not in x
    cell = cv.at.profiles(x, g)[0]
    profile = x.groupby(FIELDS, dropna=False, sort=False).ngroup().to_numpy()
    fixed, _ = rn.recover(x, ids)
    _, space, age, awake = registration(fixed, g)
    route = pd.get_dummies(x.Destination, dummy_na=True, dtype=float).to_numpy()
    sleep = x.CryoSleep.eq("True").fillna(False).to_numpy(float)
    a = x.Age.fillna(29).to_numpy(float)
    minor = (a < 13).astype(float)
    start = np.c_[
        np.full(len(g), 2.0),
        0.5 * age,
        0.25 * (a - 29) / 15,
        0.4 * route,
        0.75 * awake,
        0.75 * sleep,
        0.5 * age * awake[:, None],
        0.25 * route * sleep[:, None],
        0.3 * x[FIELDS].isna().to_numpy(float),
    ]
    size = np.bincount(g)[g]

    def other(v):
        return (np.bincount(g, weights=v)[g] - v) / np.maximum(1, size - 1)

    party = np.c_[np.log(size), size > 1, other(sleep), other(cell < 4), other(minor), other(a) / 35]
    deck = fixed.Deck.fillna("?").to_numpy()
    right = fixed.Side.eq("S").fillna(False).to_numpy(float)
    loc = np.c_[space, 0.45 * (deck[:, None] == np.array(list("EFG"))), 0.30 * right, 0.30 * party]
    loc = np.c_[loc, 0.30 * loc * minor[:, None], 0.25 * loc * sleep[:, None]]
    density = rn.neighborhoods.solo_fields(fixed, cell)[0]
    near = np.c_[
        density[3], density[15], rn.adjacent_solo.field(fixed, g)[0], rn.adjacent_party.field(fixed, g)
    ]
    assert np.isfinite(np.c_[start, loc, near]).all()
    return cell, profile, start, loc, np.c_[loc, 0.25 * near]


def pack(profile, labels):
    _, index, counts = np.unique(profile, return_inverse=True, return_counts=True)
    successes = np.bincount(index, weights=labels).astype(int)
    mixed = (successes > 0) & (successes < counts)
    # Score the smaller class. Negating every logit gives the complementary problem.
    complement = 2 * successes > counts
    sign = np.where(complement[index], -1.0, 1.0)
    k = np.minimum(successes, counts - successes)[mixed]
    ids = np.flatnonzero(mixed[index])
    ids = ids[np.argsort(index[ids], kind="stable")]
    sizes = counts[mixed]
    active = np.arange(sizes.max())[:, None] < sizes
    cells = np.zeros(active.shape, int)
    cells.T[active.T] = ids
    return cells, active, k, sign


def exact(logits, labels, groups):
    cells, active, k, sign = groups
    s = logits * sign
    h = s[cells]
    # Centering each stratum leaves its conditional likelihood unchanged.
    center = np.sum(h * active, axis=0) / active.sum(0)
    w = np.exp(h - center) * active
    y = np.where(sign < 0, 1.0 - labels, labels)
    rows = np.arange(len(k))
    coeff = np.zeros((len(w) + 1, len(k), k.max() + 1))
    coeff[0, :, 0] = 1.0
    for j, u in enumerate(w):
        coeff[j + 1] = coeff[j]
        coeff[j + 1, :, 1:] += u[:, None] * coeff[j, :, :-1]
    norm = coeff[-1, rows, k]
    loss = np.sum(np.log(norm) + k * center) - np.sum(h * active * y[cells])
    adj = np.zeros_like(coeff[0])
    adj[rows, k] = 1.0 / norm
    marginal = np.zeros_like(h)
    for j in reversed(range(len(w))):
        marginal[j] = w[j] * np.sum(adj[:, 1:] * coeff[j, :, :-1], 1)
        adj[:, :-1] += w[j, :, None] * adj[:, 1:]
    grad = np.zeros_like(logits)
    idx = cells[active]
    grad[idx] = (marginal[active] - y[idx]) * sign[idx]
    return loss, grad


def verify():
    rng = np.random.default_rng(381)
    h = rng.normal(size=19)
    y = np.array([0, 1, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0])
    b = np.repeat(np.arange(5), [4, 5, 3, 6, 1])
    z = 0.0
    diff = -y.astype(float)
    for j in range(5):
        i = np.flatnonzero(b == j)
        options = np.array(list(combinations(i, y[i].sum())), int)
        mass = h[options].sum(1)
        denom = logsumexp(mass)
        z += denom - y[i] @ h[i]
        np.add.at(diff, options, np.broadcast_to(np.exp(mass[:, None] - denom), options.shape))
    for v in (h, h + 10 * b):
        val, d = exact(v, y, pack(b, y))
        np.testing.assert_allclose(np.r_[val, d], np.r_[z, diff], rtol=0, atol=1e-11)


def estimate(X, y, offset=0.0, groups=None):
    def objective(beta):
        h = X @ beta + offset
        if groups is not None:
            value, grad = exact(h, y, groups)
        else:
            value, grad = np.logaddexp(0.0, h).sum() - y @ h, expit(h) - y
        return value + 0.5 * beta @ beta, X.T @ grad + beta

    sol = minimize(
        objective,
        np.zeros(X.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-14, gtol=1e-9, maxiter=400),
    )
    beta = sol.x
    if groups is None:
        # Final Newton step for correlated registration and location indicators.
        p = expit(X @ beta + offset)
        info = X.T @ ((p * (1.0 - p))[:, None] * X) + np.eye(len(beta))
        beta = beta - np.linalg.solve(info, sol.jac)
    assert np.linalg.norm(objective(beta)[1], np.inf) < 1e-4, sol
    return beta


def panel(y, g, fold, ref, count, inputs):
    cell, profile, start, loc, full = inputs
    i = np.flatnonzero(cell[: len(y)] == 4)
    out = np.tile(ref, (len(NAMES), 1))
    details = []
    design = np.c_[start, full]
    for k in range(count):
        t = i[fold[i] % count != k]
        q = i[fold[i] % count == k]
        assert not np.intersect1d(g[t], g[: len(y)][fold % count == k]).size
        groups = pack(profile[t], y[t])

        def fit(D):
            h = D @ estimate(D[t], y[t], groups=groups)
            alpha = estimate(start[t], y[t], offset=h[t])
            return expit(h[q] + start[q] @ alpha)

        cond = fit(full)
        joint = expit(design[q] @ estimate(design[t], y[t]))
        out[:3, q] = 0.75 * ref[q] + 0.25 * np.stack([cond, joint, fit(loc)])
        out[3:, q] = np.stack([cond, joint])
        details.append([len(t), len(q), len(groups[2]), int(groups[1].sum())])
    assert np.all((out > 0) & (out < 1))
    return (ref, out), details


def run():
    verify()
    x, y, g, ids = cv.b.load_manifest()
    f, final, _, sha = sc.inputs(y, g, ids)
    inputs = design(x, g, ids)
    cell, profile = inputs[:2]
    n = len(y)
    i = np.flatnonzero(cell[:n] == 4)
    groups = pack(profile[i], y[i])
    cv.equal([len(i), len(groups[2]), groups[1].sum()], [1777, 162, 1327])
    pairs, details = zip(
        *(panel(y, g, f, ref, m, inputs) for m, ref in zip((6, 12), final[1:], strict=True)), strict=True
    )
    stats, ok = ct.summarize(y, g, final, pairs, cell[:n] < 4, NAMES)
    a, b = (stats[k] for k in NAMES[:2])
    gain = all(
        (np.asarray(a[name]) > np.asarray(b[name])).all() for name in ("net_by_split", "by_split_log_gain")
    )
    report = dict(
        protocol=PROTOCOL,
        sources=sha,
        profile=FIELDS,
        train=len(i),
        test=int((cell[n:] == 4).sum()),
        split=["train", "held", "mixed_profiles", "mixed_rows"],
        details=details,
        stats=stats,
        advance=ok and gain,
        limits="Shared development outcomes in two related partitions. Conditional counts use training orders only. Selection is exploratory.",
    )
    (cv.REPORT / "profile_odds.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
