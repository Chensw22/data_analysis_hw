"""Test smooth age-dependent neighborhood effects on eligible adults over fixed booking splits."""

import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import cabin_width as cw, profile_odds as po

oc, fs, ps, cv, tr, rb = cw.oc, cw.fs, cw.ps, cw.cv, cw.tr, cw.rb
PROTOCOL = "5de85a68"
NAMES = ("age", "full", "outer", "near", "separate", "threshold", "middle", "constant", "blend")


def design(args, cell):
    x, _, g, ids = args
    inputs = oc.an.design(x, g, ids, cell)
    band, side, _, D = inputs
    base, _, reg, _, loc = po.design(x, g, ids)
    cv.equal(base, cell)
    near = D[:, 0]
    far = D[:, 1:3].sum(1)
    z = near + far
    a = (x.Age.fillna(18).to_numpy() - 18) / 30
    X = np.c_[reg, loc, 0.5 * near * side, 0.5 * near * ~side]
    blocks = [a * z, a * far, a * near, np.c_[a * near, a * far], (band == 3) * z, (a - 0.4) * z, z]
    return X, [0.5 * v.reshape(len(g), -1) for v in blocks], inputs


def solve(X, y, q, check):
    b = po.estimate(X, y)
    if check:
        w = np.zeros_like(b)
        for _ in range(20):
            p = expit(X @ w)
            H = (X.T * (p * (1 - p))) @ X + np.eye(len(b))
            step = np.linalg.solve(H, X.T @ (p - y) + w)
            w -= step
            if abs(step).max() < 1e-11:
                break
        np.testing.assert_allclose(w, b, atol=1e-8, rtol=0)
    return q @ b, b


def predict(X, blocks, band, g, y, r, plans):
    out = np.tile(r, (len(NAMES), 1))
    native = np.tile(r, (2, 1))
    coef = []
    for j, (t, q) in enumerate(plans):
        assert max(t) < len(y) and not np.intersect1d(g[t], g[q]).size
        t = t[band[t] > 0]
        q = q[band[q] > 0]
        base, w = solve(X[t], y[t], X[q], j == 0)
        if j == 0:
            null = po.estimate(np.c_[X[t], np.zeros(len(t))], y[t])
            np.testing.assert_allclose(null, np.r_[w, 0], atol=1e-8, rtol=0)
        deltas = []
        for k, U in enumerate(blocks):
            pred, b = solve(np.c_[X[t], U[t]], y[t], np.c_[X[q], U[q]], j == 0)
            if k == 0:
                coef.append(round(float(b[-1]), 7))
                native[:, q] = expit(np.stack([base, pred]))
            deltas.append(pred - base)
        shifts = np.stack([0.5 * deltas[0], deltas[0], *(0.5 * v for v in deltas[1:])])
        out[:-1, q] = tr.shift(r[q], shifts)
        out[-1, q] = 0.75 * r[q] + 0.25 * native[1, q]
    assert ((out > 0) & (out < 1)).all()
    return out, native, coef


def run():
    args, cell, panels, folds, combined, pooled, sources, z = cw.references()
    x, y, g, ids = args
    n = len(y)
    X, blocks, inputs = design(args, cell)
    band = inputs[0]
    age = x.Age.to_numpy(float)
    check = rb.report("cabin_width")
    assert check["protocol"] == cw.PROTOCOL
    assert cw.legacy(args, cell, z, inputs, age) == check["history"]
    take = band[:n] > 0
    cv.equal([sum(take), sum(band[n:] > 0)], [651, 323])
    parts = []
    native = {}
    weights = {}
    for name, f, r in zip(panels, folds, combined, strict=True):
        plans = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f)]
        out, other, weights[name] = predict(X, blocks, band, g, y, r, plans)
        cv.equal(out[:, ~take], np.tile(r[~take], (len(out), 1)))
        native[name] = ps.po.paired(y, take, *other)
        parts.append((r, out))
    result = ps.evaluate(args, folds, panels, parts, NAMES)
    cv.equal(pooled[take], combined[0, take])
    test = np.tile(pooled, (len(NAMES), 1))
    test[:, take] = parts[0][1][:, take]
    paired = {key: ps.po.paired(y, slice(None), pooled, v) for key, v in zip(NAMES, test, strict=True)}
    intervals = {
        key: cv.up.sleep_propensity.assess(y, unit, [(pooled, test)], NAMES)[0]
        for key, unit in (("orders", g[:n]), ("blocks", (g[:n] - 1) // 128))
    }
    f = z["fold"]
    r = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    plans = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(5)] + [
        (np.arange(n), np.arange(n, len(g)))
    ]
    out, _, coefs = predict(X, blocks, band, g, y, r, plans)
    allowed, veto = cw.anchors(args, cell, z, r, band)
    history = cw.replay(g, y, f, z, r, out, allowed, veto, NAMES, coefs)
    row = history["variants"][NAMES[0]]["replace"]
    stable = all(min(row[k]["folds"]) >= 0 for k in ("original", "restored"))
    for key in ("orders", "blocks"):
        stable &= row[key][1] > 0 and min(intervals[key][NAMES[0]][k][1] for k in ("net", "log_gain")) > 0
    result.update(
        protocol=PROTOCOL,
        methods=NAMES,
        panels=panels,
        sources=sources,
        pooled=paired,
        intervals=intervals,
        history=history,
        native=native,
        coefficients=weights,
        selected=bool(result["advance"] and stable),
        limits="Model comparison on previously selected passengers and radii. The two proxies coincide among solo adults. Predictions do not use query outcomes.",
    )
    for key, val in paired.items():
        row = history["variants"][key]["replace"]
        print(key, val["after"], row["orders"], row["formal"])
    (cv.REPORT / "cabin_gradient.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
