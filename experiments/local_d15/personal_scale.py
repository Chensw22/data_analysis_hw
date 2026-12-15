"""Fit the variance of a one- or two-state threshold on visible booking characteristics."""

import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, ndtr
from threadpoolctl import threadpool_limits
from experiments.local_d15.registration_boost import cv, lin, jp, NPAID, evaluate

PROTOCOL = "79369ea0"
NAMES = ("scale", "fixed", "paid", "nonpayer")
LIMIT = np.log(3.0)


def features(x):
    age = x[:, 0]
    bins = np.where(np.isfinite(age), np.digitize(age, [5, 13, 18, 25, 45]), 6)
    side, size, deck_f, mars, sleep, peers, children = x[:, [2, 5, 11, 16, 17, 21, 23]].T
    return 0.25 * np.c_[np.eye(7)[bins], size > 1, peers > 0, children > 0, mars, deck_f, side, sleep]


def model(theta, data, sign=None):
    X, Z, V, W = data
    d = X.shape[1]
    b = theta[:d]
    s = theta[-W.shape[1] :]
    v = np.tanh(W @ s / LIMIT)
    precision = np.exp(-LIMIT * v)
    low = (X @ b) * precision
    if Z is not None:
        gap = theta[d + Z.shape[1]]
        gate = V + Z @ theta[d : d + Z.shape[1]]
        high = low + 3 * gap * precision
    if sign is None:
        p = ndtr(low)
        if Z is not None:
            p = p + expit(gate) * (ndtr(high) - p)
        return p, 1.0 / precision
    ll, dl = lin.response(sign * low, False)
    if Z is None:
        lower = dl * sign
        slope = X.T @ (lower * precision)
        ds = lower * low
    else:
        upper, du = lin.response(sign * high, False)
        part = upper + log_expit(gate)
        ll = np.logaddexp(ll + log_expit(-gate), part)
        post = np.exp(part - ll)
        lower = sign * (1.0 - post) * dl
        higher = sign * post * du
        slope = np.r_[
            X.T @ ((lower + higher) * precision), Z.T @ (post - expit(gate)), 3 * (higher @ precision)
        ]
        ds = lower * low + higher * high
    return 0.5 * theta @ theta - ll.sum(), theta - np.r_[slope, -W.T @ (ds * (1 - v * v))]


def forecast(arrays, W, t, q, y, paid):
    A, B, R, S, Z, V = arrays
    if paid:
        init = np.concatenate(lin.coefficients(t, jp.EMPTY, arrays, y, jp.EMPTY, "separate"))
        X = np.c_[A, R]
    else:
        init = np.concatenate(jp.independent(B[t], S[t], y))
        X = np.c_[B, S]
        Z = V = None
    W = W - W[t].mean(0)

    def take(i):
        return X[i], Z[i] if paid else None, V[i] if paid else None, W[i]

    train, test = take(t), take(q)
    start = np.r_[init, np.zeros(W.shape[1])]
    bounds = [(None, None)] * len(start)
    if paid:
        neg, pos = (None, 0), (0, None)
        bounds[A.shape[1] - 5 : A.shape[1]] = [neg, pos, pos, neg, neg]
        bounds[len(init) - 1] = pos
    args = (train, 2.0 * y - 1)
    out = [model(start, test)[0]]
    for frozen in [False, True]:
        limits = bounds if not frozen else [(v, v) for v in init] + bounds[len(init) :]
        optimum = minimize(
            model,
            start,
            args=args,
            jac=True,
            bounds=limits,
            method="L-BFGS-B",
            options=dict(ftol=1e-11, maxcor=25, maxiter=1500),
        )
        assert optimum.success and optimum.fun <= model(start, *args)[0] + 1e-8, optimum.message
        pred, scale = model(optimum.x, test)
        assert ((scale >= 1 / 3 - 1e-10) & (scale <= 3 + 1e-10)).all()
        out.append(pred)
    return out


def panel(X, idx, arrays, f, labels, g):
    out = np.full((len(NAMES) + 1, len(idx)), np.nan)
    W = features(X)
    for k in np.unique(f):
        for off, part in [(0, idx[:NPAID]), (NPAID, idx[NPAID:])]:
            t = np.flatnonzero(f[part] != k)
            q = np.flatnonzero(f[part] == k)
            assert not np.intersect1d(g[part[t]], g[: len(labels)][f == k]).size
            p, a, b = forecast(arrays, W[off : off + len(part)], t, q, labels[part[t]], off == 0)
            out[:, off + q] = [a, b, p if off else a, a if off else p, p]
    return out


def run():
    hashes, stats, detail, passed = evaluate(panel, NAMES)
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        stats=stats,
        native=detail,
        advance=bool(passed),
        limits="All folds reuse development labels. A personal variance scale cannot be identified independently of every possible nonlinear change in the mean.",
    )
    (cv.REPORT / "personal_scale.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
