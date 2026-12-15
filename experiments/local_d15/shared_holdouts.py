"""Calibrate each booking using only predictions that excluded both it and the reference booking."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import panel_overlap as po, adjacent_covariance as ac
from experiments.local_d15.panel_overlap import cv, sc

PROTOCOL = "de5446af"
NAMES = ("joint", "intercept", "slope", "context", "largest", "nested")
NESTED = [1, 6, 7]


def predictor(p):
    return np.clip(logit(p), -3.0, 3.0)


def solve(X, y, p):
    W = p * (1 - p)
    H = X.swapaxes(1, 2)
    info = (H * W[:, None, :]) @ X + sc.PENALTY * np.eye(X.shape[2])
    grad = H @ (y - p)[:, :, None]
    return np.linalg.solve(info, grad)[..., 0]


def estimate(P, G, F, Y, D, sizes, Q):
    keep = (F[:, Q, None] == F[:, None, :]) & (G[Q, None] != G)[None]
    support = keep.sum(axis=0)
    live = support > 0
    y = np.zeros(live.shape)
    q, u = np.nonzero(live)
    y[q, u] = Y[u]
    if not np.isfinite(y).all():
        raise ValueError("Invalid calibration labels")
    total = (keep * P[:, None, :]).sum(0)
    # Unsupported pairs have zero residual and zero information.
    p = total / np.maximum(1, support)
    choice = np.where(keep, sizes[:, None, :], np.inf).argmin(0)
    assert np.all(keep[choice[q, u], q, u])
    largest = P[choice, np.arange(len(G))] * live
    nested = (keep[NESTED] * P[NESTED, None, :]).sum(0) / np.maximum(1, keep[NESTED].sum(0))

    def matrix(z):
        return np.stack([np.ones_like(z), predictor(np.where(z > 0, z, 0.5))], 2)

    X = matrix(p)
    full = np.concatenate((X, np.broadcast_to(D, (len(Q), *D.shape))), axis=-1)
    B = np.zeros((len(NAMES), len(Q), 4))
    B[0, :, :2] = solve(X, y, p)
    B[1, :, :1] = solve(X[:, :, :1], y, p)
    B[2, :, 1:2] = solve(X[:, :, 1:], y, p)
    B[3] = solve(full, y, p)
    B[4, :, :2] = solve(matrix(largest), y, largest)
    B[5, :, :2] = solve(matrix(nested), y * (nested > 0), nested)
    return B, np.stack([live.sum(1), (nested > 0).sum(1), (G[Q, None] != G).sum(1)], axis=1)


def verify(i, P, G, F, Y, D, sizes, expected):
    # Rebuild one fit without using the vectorized mask or any label for this booking.
    masked = Y.astype(float)
    masked[G == G[i]] = np.nan
    params, counts = estimate(P, G, F, masked, D, sizes, np.array([i]))
    np.testing.assert_allclose(params[:, 0], expected, atol=1e-11, rtol=0)
    t = []
    prob = []
    best = []
    for j in np.flatnonzero(G != G[i]):
        subset = [a for a in range(len(F)) if F[a, i] == F[a, j]]
        if subset:
            t.append(j)
            prob.append(P[subset, j].mean())
            best.append(P[min(subset, key=lambda k: sizes[k, j]), j])
    cv.equal(len(t), counts[0, 0])
    drift = 0.0
    for j, source in [(0, prob), (4, best)]:
        p = np.array(source)
        X = np.c_[np.ones(len(t)), predictor(p)]
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 16 * np.eye(2), X.T @ (masked[t] - p))
        drift = max(drift, np.max(abs(step - expected[j, :2])))
    assert drift < 1e-10
    return float(drift)


def coefficients(groups, p, folds, y, cell, D):
    n = len(y)
    out = np.empty((len(NAMES), n, 4))
    counts = np.empty((n, 3), int)
    drift = []
    for c in range(6):
        rows = np.flatnonzero(cell == c)
        _, first, inv = np.unique(groups[rows], return_index=True, return_inverse=True)
        sizes = np.stack([np.bincount(v)[v] for v in folds])
        a = p[:, rows], groups[rows], folds[:, rows], y[rows], D[rows], sizes[:, rows]
        pieces = [estimate(*a, first[start : start + 48]) for start in range(0, len(first), 48)]
        b = np.concatenate([piece[0] for piece in pieces], axis=1)
        out[:, rows] = b[:, inv]
        counts[rows] = np.vstack([piece[1] for piece in pieces])[inv]
        for t in (0, len(first) // 2, len(first) - 1):
            drift.append(verify(first[t], *a, b[:, t]))
        print(c, len(first), counts[rows].mean(0).round(1), flush=True)
    return out, counts, max(drift)


def apply(B, p, D):
    X = np.c_[np.ones(len(p)), predictor(p), D]
    return p, expit(logit(p) + (B * X).sum(-1))


def run():
    x, y, g, ids = cv.b.load_manifest()
    yy, groups, p, names, folds, sha = po.load()
    cv.equal(y, yy)
    cv.equal(groups, g[: len(y)])
    f, final, _, _ = sc.inputs(y, g, ids)
    cv.equal(p[NESTED], final)
    _, ord_inv = np.unique(groups, return_inverse=True)
    cells = cv.at.profiles(x, g)[0][: len(y)]
    D = np.c_[x.Side.eq("S").to_numpy(float, na_value=0), np.bincount(g)[g] > 1][: len(y)]
    B, counts, error = coefficients(groups, p, folds[:, ord_inv], y, cells, D)
    parts = [apply(B, r, D) for r in final[1:]]
    stats, ok = ac.ct.summarize(y, g, final, parts, cells < 4, NAMES)
    mean = apply(B, final[1:].mean(0), D)
    extra, _ = cv.up.sleep_propensity.assess(y, groups, [mean], NAMES)
    masks = ac.unanimous(y, g, ids, f, [*parts, mean], NAMES)
    top = masks["joint"]
    ok = (
        ok
        and min(np.subtract(top["repaired"], top["broken"])) > 0
        and min(extra["joint"][a][0] for a in ("net", "log_gain")) > 0
    )
    totals = counts.sum(0)
    report = dict(
        protocol=PROTOCOL,
        sources=sha,
        panels=names,
        counts_order=["any", "nested", "other_same_cell"],
        counts=totals.tolist(),
        coverage=(totals[:2] / totals[2]).round(6).tolist(),
        verification=error,
        orders=len(np.unique(groups)),
        stats=stats,
        mean=extra,
        unanimous=masks,
        advance=bool(ok),
        limits="Whole query bookings were excluded from every reference prediction used for calibration. Overlapping development panels are not independent replications.",
    )
    (cv.REPORT / "shared_holdouts.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
