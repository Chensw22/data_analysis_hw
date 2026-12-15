"""Isolate calibration attributable to the change of fare state."""

import json
import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits
from experiments.local_d15 import bill_moments as bm

fs, ps, cv, tr = bm.fs, bm.ps, bm.cv, bm.tr
PROTOCOL = "da8438c8"
NAMES = ("ratio", "squared", "threshold", "separate", "low", "complement", "full", "refit")


def ratio(values, complete):
    a, b, w, m = values
    total = m * (1 - m)
    between = (m - a) * (b - m)
    np.testing.assert_allclose(
        between[complete], (w * (1 - w) * (b - a) ** 2)[complete], atol=1.0e-12, rtol=0
    )
    effective = np.divide(m - a, b - a, out=np.zeros_like(m), where=b > a).clip(0, 1)
    np.testing.assert_allclose(
        total, between + (1 - effective) * a * (1 - a) + effective * b * (1 - b), atol=1e-12, rtol=0
    )
    return np.divide(between, total, out=np.zeros_like(m), where=total > 0).clip(0, 1)


def apply(p, values, cell, r):
    a, b, _, m = values
    X = np.c_[b - m, m - a]
    low = np.where(cell == 1, a, 0).clip(1e-12, 1 - 1e-12)
    high = b.clip(1e-12, 1 - 1e-12)

    def transform(d):
        return np.clip(p / (p + (1 - p) * np.exp(-d)), low, high)

    def solve(A):
        def score(w):
            return A.T @ (transform(A @ w) - m) + len(p) * bm.RATE * w

        beta = least_squares(score, np.zeros(2), ftol=1e-13, xtol=1e-13, gtol=1e-13).x
        assert abs(score(beta)).max() < 1e-8
        return 0.5 * (A @ beta)

    step = solve(X)
    weights = np.stack([r, r * r, r >= 0.8, (a <= 0.1) & (b >= 0.9), a < 0.05, 1 - r, 2 * r])
    out = transform(np.vstack([weights * step, solve(r[:, None] * X)]))
    original = transform(step)
    np.testing.assert_allclose(original, bm.estimates(p, cell, values)[0][0], rtol=0, atol=1e-10)
    return out, original


def panel(r, i, tags, values, cell, complete):
    out = np.tile(r, (len(NAMES), 1))
    old = r.copy()
    rho = ratio(values, complete)
    for k in np.unique(tags):
        loc = tags == k
        q = i[loc]
        out[:, q], old[q] = apply(r[q], values[:, loc], cell[q], rho[loc])
    assert ((out > 0) & (out < 1)).all()
    return out, old, rho


def run():
    args, cell, panels, folds, ref, sources, z = fs.references()
    x, y, g, ids = args
    n = len(y)
    pay = ps.lin.design(x, g, ids)[0]
    old = fs.rb.report("bill_moments")
    assert old["protocol"] == bm.PROTOCOL
    original = old["order"]["half"]
    i = z["paid"]
    comp = np.isin(i, pay)
    parts = []
    buckets = []
    for j, (name, f, r) in enumerate(zip(panels, folds, ref, strict=True)):
        out, u, rho = panel(r, i, f[i], z["dev"][1, j], cell, comp)
        score = ps.po.paired(y, slice(None), r, u)
        cv.equal([score["fixed"], score["harmed"]], [original["fixed"][j], original["harmed"][j]])
        assert abs(score["log_gain"] - original["by_split_log_gain"][j]) < 6e-5
        parts.append((r, out))
        bins = np.digitize(rho, [0.2, 0.5, 0.8])
        buckets.append(
            [dict(n=int((bins == b).sum()), **ps.po.paired(y, i[bins == b], r, out[0])) for b in range(4)]
        )
        print(name, ps.po.paired(y, slice(None), r, out[0]), flush=True)
    r = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    sel = z["rows"] >= n
    ask = z["rows"][sel]
    test, check, rho = panel(r, ask, np.zeros(len(ask), int), z["full"][1][:, sel], cell, np.isin(ask, pay))
    for k, v in tr.formal(r[n:], check[None, n:], z).items():
        cv.equal(v[0], old["formal"][k][0])
    result = tr.assess(args, cell, panels, folds, ref, z, parts, NAMES)
    result.update(
        protocol=PROTOCOL,
        methods=NAMES,
        panels=panels,
        sources=sources,
        by_ratio=buckets,
        formal_ratio=np.bincount(np.digitize(rho, [0.2, 0.5, 0.8])).tolist(),
        formal=tr.formal(r[n:], test[:, n:], z),
        limits="Held predictions only. Partial bills use two integrated endpoints as a proxy. Development errors by endpoint were examined before weighting.",
    )
    (cv.REPORT / "state_fraction.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
