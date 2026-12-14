"""Align rounded log bills by age and route, without using fares or transport labels for lookup."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import booking3, joint_prices, late_transfer, signed_tariff, sleep_propensity
from experiments.local_d14.roster_contrasts import FEES, REPORT, profiles

AGE = np.array([[220.0, 0, 114.9], [0, 0, 7.78], [76.6, 76.6, 0]])
ROUTE = np.array([[-114.35, -160.1, 0], [118.15, -388.72, 0], [227.58, np.nan, 0]])
PEAK = np.array([22.1, 93.84, 125.0])
HOME = ("Earth", "Mars", "Europa")
ARMS = ("aligned", "age", "route", "reversed", "displaced", "direct")


def inputs(x, g):
    assert "Transported" not in x
    cell = profiles(x, g)[0]
    a = x.Age.to_numpy(float)
    age = np.digitize(a, [18, 25])
    route = (
        x.Destination.map({"55 Cancri e": 0, "PSO J318.5-22": 1, "TRAPPIST-1e": 2}).fillna(-1).to_numpy(int)
    )
    fees = x[FEES].to_numpy(float)
    service = fees[:, [0, 3, 4]].sum(1) > fees[:, [1, 2]].sum(1)
    valid = np.isfinite(a) & (route >= 0) & (fees.sum(1) > 0)
    for h, alpha in enumerate(joint_prices.missing_share.ALPHA):
        ok = valid & np.isfinite(ROUTE[h, route]) & ((cell < 2) if h == 0 else (cell == h + 1))
        i = np.flatnonzero(ok)
        v, s = joint_prices.amounts(fees[i], alpha, True)
        yield h, i, 1000 * np.log(v), 1000 * s / v, age[i], route[i], service[i]


def neighbors(g, L, w, delta):
    # No passenger from the same booking contributes. Truncate the kernel at 6 standard deviations.
    order = np.argsort(L)
    width = 6 * np.sqrt(w**2 + w.max() ** 2 + 0.15**2)
    lo = np.searchsorted(L[order], L + delta - width)
    hi = np.searchsorted(L[order], L + delta + width, side="right")
    n = hi - lo
    i = np.repeat(np.arange(len(g)), n)
    j = order[np.arange(n.sum()) + np.repeat(hi - n.cumsum(), n)]
    residual = (L[j] - L[i] - delta) / np.sqrt(w[j] ** 2 + w[i] ** 2 + 0.15**2)
    mask = (g[j] != g[i]) & (abs(residual) <= 6)
    return i[mask], j[mask], np.exp(-0.5 * residual[mask] ** 2)


def fields(g, L, w, peak, a, r):
    mass = []
    details = {}
    for delta in (-peak, 0, peak):
        i, j, k = neighbors(g, L, w, delta)
        mass.append(np.bincount(i, weights=k, minlength=len(g)))
        if delta == 0:
            for col, rows in dict(
                age=a[i] != a[j], route=r[i] != r[j], either=(a[i] != a[j]) | (r[i] != r[j])
            ).items():
                details[col] = round(float(k[rows].sum() / 2), 3)
    low, same, high = np.log1p(mass)
    return np.c_[low - same, low - high], details


def design(x, g, n):
    z = np.zeros((len(ARMS), len(g), 2))
    code = np.full(len(g), -1, int)
    totals = {}
    for h, i, L, w, a, r, service in inputs(x, g):
        da, dr = AGE[h, a], ROUTE[h, r]
        code[i] = 2 * h + service
        info = {}
        for b, (d, e) in enumerate(((da + dr, 0), (da, 0), (dr, 0), (-da - dr, 0), (da + dr, 10), (0, 0))):
            z[b, i], info[ARMS[b] if b < 5 else "none"] = fields(g[i], L - d, w, PEAK[h] + e, a, r)
        totals[HOME[h]] = dict(train=int((i < n).sum()), test=int((i >= n).sum()), counts=info)
    return code, z, totals


def correction(t, q, z, y, p):
    # Last design contains the unadjusted contrast. Project the five new designs onto it.
    V = np.c_[np.ones(len(t)), z[-1, t]]
    W = np.c_[np.ones(len(q)), z[-1, q]]
    hess = p * (1 - p)
    proj = np.linalg.solve((V.T * hess) @ V + np.eye(3), V.T * hess)
    B = proj @ z[:-1, t]

    def stack(raw, base):
        return np.concatenate((raw[:-1] - base @ B, raw[:1]))

    X = stack(z[:, t], V)
    Z = stack(z[:, q], W)
    A = X.swapaxes(1, 2)
    b = np.linalg.solve((A * hess) @ X + 8 * np.eye(2), A @ (y - p)[:, None])
    return (Z @ b)[..., 0]


def panel(key, x, y, g, ids, code, z):
    fold, p, _ = late_transfer.inputs(key, ids, g, len(y))
    out = np.tile(p, (len(z), 1))
    seen = np.zeros(len(y), int)
    for k, (t, q, teacher) in enumerate(signed_tariff.teachers(key, x, y, g, ids, fold)):
        np.testing.assert_array_equal(np.flatnonzero(fold == k), q)
        np.testing.assert_array_equal(np.flatnonzero(fold != k), t)
        assert not np.intersect1d(g[t], g[q]).size
        for j in range(6):
            i = code[t] == j
            b = q[code[q] == j]
            seen[b] += 1
            d = correction(t[i], b, z, y[t[i]], teacher[i])
            out[:, b] = expit(logit(p[b]) + d)
    np.testing.assert_array_equal(seen, code[: len(y)] >= 0)
    return p, out


def run():
    x, y, g, ids = booking3.load_manifest()
    code, z, totals = design(x, g, len(y))
    parts = [panel(k, x, y, g, ids, code, z) for k in late_transfer.PANELS]
    results, ok = sleep_propensity.assess(y, g, parts, ARMS)
    for h, name in enumerate(HOME):
        rm = code[: len(y)] // 2 == h
        rows = []
        for p, est in parts:
            a = p[rm]
            b = est[0, rm]
            target = y[rm]
            net = np.sum((b >= 0.5) == target) - np.sum((a >= 0.5) == target)
            gain = np.log(np.where(target, b / a, (1 - b) / (1 - a))).sum()
            rows.append([int(net), round(float(gain), 4)])
        totals[name]["aligned_net_log_gain"] = rows
        print(name, totals[name]["counts"]["none"], totals[name]["counts"]["aligned"], rows)
    report = dict(
        protocol="0b78aa69",
        panels=late_transfer.PANELS,
        per_planet=totals,
        order=["mean", "lower", "upper"],
        results=results,
        advance=ok,
        limits="Age and route offsets estimated from visible cross-order price differences. Class-specific price peaks inspected in development. Panels share outcomes.",
    )
    (REPORT / "aligned_prices.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
