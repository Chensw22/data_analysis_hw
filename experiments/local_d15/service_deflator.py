"""Do visible price shifts modify the effect of the five services on transport?"""

import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, ndtr
from threadpoolctl import threadpool_limits
from experiments.local_d14 import aligned_prices as ap
from experiments.local_d15 import track_probit as tp
from experiments.local_d15.track_probit import cv, lin

PROTOCOL = "9ae091d4"
NAMES = ("estimated", "fixed", "age", "route", "continuous")
FEE = slice(-9, -4)


def design(x, g, pay, arrays):
    A, _, R, _, Z, V = arrays
    rates = np.full((len(x), 2), np.nan)
    for h, i, _, _, a, r, _ in ap.inputs(x, g):
        if h < 2:
            rates[i] = np.c_[ap.AGE[h, a], ap.ROUTE[h, r]] / 1000
    age, route = rates[pay].T
    trend = 0.2 * np.clip((x.Age.to_numpy(float)[pay] - 30) / 15, -2, 2)
    changes = np.c_[age + route, age + route, age, route, trend]
    X = np.c_[A, R]
    assert np.isfinite(changes).all()
    np.testing.assert_allclose(X[:, FEE], x[ap.FEES].to_numpy(float)[pay] * 0.003, atol=1e-12, rtol=0)
    return X, Z, V, changes


def model(theta, rows, sign=None):
    X, Z, V, d = rows
    n = X.shape[1]
    b = theta[:n]
    k = np.exp(-theta[-1] * d)
    bill = X[:, FEE] @ b[FEE]
    lo = X @ b + (k - 1) * bill
    hi = lo + 3 * theta[-2]
    u = V + Z @ theta[n:-2]
    if sign is None:
        lower = ndtr(lo)
        return lower + expit(u) * (ndtr(hi) - lower)
    low, dl = lin.response(sign * lo, False)
    high, dh = lin.response(sign * hi, False)
    high += log_expit(u)
    ll = np.logaddexp(low + log_expit(-u), high)
    w = np.exp(high - ll)
    right = w * sign * dh
    slope = right + (1 - w) * sign * dl
    grad = X.T @ slope
    grad[FEE] = X[:, FEE].T @ (slope * k)
    total = np.r_[grad, Z.T @ (w - expit(u)), 3 * right.sum(), -slope @ (d * k * bill)]
    return 0.5 * theta @ theta - ll.sum(), theta - total


def compare(start, material, t, labels, q):
    X, Z, V, D = material
    sign = 2.0 * labels - 1.0
    seed = np.r_[start, 0.0]
    bounds = [(None, None)] * len(seed)
    m = X.shape[1] - 9
    neg, pos = (None, 0), (0, None)
    bounds[m : m + 5] = [neg, pos, pos, neg, neg]
    bounds[-2] = pos
    Xt = X[t], Z[t], V[t]
    Xq = X[q], Z[q], V[q]
    p = [model(seed, (*Xq, D[q, 0]))]
    slopes = {}
    for j, name in enumerate(NAMES):
        bounds[-1] = (1.0, 1.0) if name == "fixed" else (-3.0, 3.0)
        rows = (*Xt, D[t, j])
        opt = minimize(
            model,
            seed,
            args=(rows, sign),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options=dict(ftol=1e-11, maxcor=25, maxiter=1500),
        )
        assert opt.success, opt.message
        if name != "fixed":
            assert opt.fun <= model(seed, rows, sign)[0] + 1e-8
        slopes[name] = round(float(opt.x[-1]), 6)
        p.append(model(opt.x, (*Xq, D[q, j])))
    return np.stack(p), slopes


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    pay, _, arrays = lin.design(x, g, ids)
    mat = design(x, g, pay, arrays)
    f, final, _, hashes = tp.sc.inputs(y, g, ids)
    parts, bills, fits = [], [], {}
    for m, ref in zip((6, 12), final[1:], strict=True):
        part, bill, fits[m] = tp.panel(args, pay, arrays, mat, f % m, ref, compare, NAMES)
        parts.append(part)
        bills.append(bill)
    i = pay[pay < len(y)]
    stats, ok = tp.ct.summarize(y, g, final, parts, np.isin(np.arange(len(y)), i), NAMES)
    native, _ = cv.up.sleep_propensity.assess(y[i], g[i], bills, NAMES)
    for r in native.values():
        r["net_by_split"] = np.subtract(r["fixed"], r["harmed"]).tolist()
    primary = native[NAMES[0]]
    passed = bool(ok and min(primary["net_by_split"] + primary["by_split_log_gain"]) > 0)
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        n=len(i),
        folds=[6, 12],
        beta=fits,
        stats=stats,
        native=native,
        advance=passed,
        limits="Both panels reuse development labels. Registration price offsets were available before the study. Only training orders determine transport parameters.",
    )
    (cv.REPORT / "service_deflator.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("advance", passed)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
