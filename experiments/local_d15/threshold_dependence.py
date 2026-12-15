"""Fit dependence of a price assignment and a threshold on nested held bookings."""

import json
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri
from threadpoolctl import threadpool_limits

from experiments.local_d15 import strata_transfer as st

fs, ps, cv = st.fs, st.ps, st.cv
PROTOCOL = "8bf38246"
NAMES = ("mixture", "positive", "negative", "equal", "opposite", "by_home")
SEED = 20270326


def joint(a, w, rho):
    # Plackett derivative after substituting sin(theta) for the correlation.
    # At a or w equal to 0 or 1 the correction vanishes.
    p = a * w
    live = (a > 0) & (a < 1) & (w > 0) & (w < 1)
    x, y = ndtri(a[live]), ndtri(w[live])
    node, weight = leggauss(16)
    width = np.arcsin(rho) * 0.5
    theta = width * (1 + node[:, None])
    t = (y - x * np.sin(theta)) / np.cos(theta)
    p[live] += width / (2 * np.pi) * (weight @ np.exp(-0.5 * (x * x + t * t)))
    return p


def probabilities(v, verify=False):
    a, b, w, ind = v
    np.testing.assert_allclose(ind, a + (b - a) * w, rtol=0, atol=2e-14)
    methods = [ind]
    for rho in (0.75, -0.75):
        p = a + joint(b, w, rho) - joint(a, w, rho)
        if verify:
            for i in np.linspace(0, len(w) - 1, 24).astype(int):

                def integrand(x):
                    return (
                        np.exp(-x * x / 2)
                        / np.sqrt(2 * np.pi)
                        * ndtr((ndtri(w[i]) - rho * x) / np.sqrt(1 - rho**2))
                    )

                extra = quad(integrand, ndtri(a[i]), ndtri(b[i]), epsabs=1e-12, epsrel=1e-12)[0]
                np.testing.assert_allclose(p[i], a[i] + extra, rtol=0, atol=5e-11)
        methods.append(p)
    methods.extend([np.maximum(a - w, 0) + np.minimum(b, w), np.minimum(a, 1 - w) + np.maximum(b + w - 1, 0)])
    out = np.stack(methods)
    assert ((out >= a - 5e-11) & (out <= b + 5e-11)).all()
    return out.clip(a, b)


def coefficients(p, y):
    score = np.where(y, p[:3], 1 - p[:3]).clip(1e-14, 1)
    d = score[1:] - score[0]

    def objective(z):
        v = score[0] + z @ d
        return z @ z - np.log(v).sum(), 2 * z - d @ (1 / v)

    res = minimize(
        objective,
        [0.1, 0.1],
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * 2,
        constraints={"type": "ineq", "fun": lambda z: 1 - z.sum(), "jac": lambda z: -np.ones(2)},
        options=dict(ftol=1e-10, maxiter=100),
    )
    assert res.success, res.message
    z = res.x
    assert z.sum() <= 1 + 1e-8
    val = np.r_[max(0, 1 - z.sum()), z]
    w = val / val.sum()
    # Every feasible directional derivative to a vertex must be nonpositive for log likelihood.
    grad = score @ (1 / (w @ score)) - np.r_[0, 2 * w[1:]]
    assert (grad.max() - w @ grad) < 0.002
    return w


def inner(g, active, train, labels, arrays):
    A, _, R, _, Z, V = arrays
    group = g[active[train]]
    orders, inv = np.unique(group, return_inverse=True)
    split = (np.random.default_rng(SEED).permutation(len(orders)) % 3)[inv]
    v = np.empty((4, len(train)))
    for k in range(3):
        t, q = split != k, split == k
        assert not np.intersect1d(group[t], group[q]).size
        b, d, e, gap = ps.lin.coefficients(train[t], ps.EMPTY, arrays, labels[t], ps.EMPTY, "separate")
        j = train[q]
        v[:, q] = fs.ub.pe.responses(A[j] @ b + R[j] @ d, V[j] + Z[j] @ e, gap)
    return probabilities(v)


def apply(args, cell, design, plans, base, ref, rows, values, check):
    _, y, g, _ = args
    pay, arrays = design
    ask = pay[np.isin(pay, np.concatenate([q for _, q in plans]))]
    index = np.searchsorted(rows, ask)
    cv.equal(rows[index], ask)
    pred = probabilities(values[:, index], check)
    home = cell[ask] == 2
    out = np.tile(ref, (len(NAMES), 1))
    alt = np.full((len(NAMES), len(ask)), np.nan)
    saved = []
    for tr, q in plans:
        assert max(tr) < len(y) and not np.intersect1d(g[tr], g[q]).size
        train = np.flatnonzero(np.isin(pay, tr))
        use = np.flatnonzero(np.isin(ask, q))
        assert np.isnan(alt[:, use]).all()
        labels = y[pay[train]]
        p = inner(g, pay, train, labels, arrays)
        w = coefficients(p, labels)
        record = [w]
        alt[0, use] = w @ pred[:3, use]
        alt[1:5, use] = pred[1:, use]
        for j in (0, 1):
            mask = (cell[pay[train]] == 2) == j
            ix = use[home[use] == j]
            b = coefficients(p[:, mask], labels[mask])
            alt[-1, ix] = b @ pred[:3, ix]
            record.append(b)
        saved.append(np.stack(record).round(6).tolist())
    assert np.isfinite(alt).all()
    low, high = values[:2, index]
    floor = np.where(cell[ask] == 1, low, 0)

    def bound(a):
        return np.minimum(high, np.maximum(floor, a)).clip(1e-12, 1 - 1e-12)

    np.testing.assert_allclose(bound(base[ask]), ref[ask], atol=1e-12, rtol=0)
    out[:, ask] = bound(base[ask] + 0.25 * (alt - pred[0]))
    inside = (alt >= 0.5) == (pred[0] >= 0.5)
    changed = out[:, ask] != ref[ask]
    assert not np.any(changed & ((high - low) == 0))
    return (
        out,
        saved,
        dict(
            n=len(ask), native_changes=(~inside).sum(1).tolist(), mean_abs=abs(alt - pred[0]).mean(1).tolist()
        ),
    )


def run():
    args, cell, names, folds, ref, sources, z = fs.references()
    x, y, g, ids = args
    n = len(y)
    pay, _, original = ps.lin.design(x, g, ids)
    cv.equal([(pay < n).sum(), (pay >= n).sum()], [3200, 1598])
    options, deck = fs.ub.jc.cr.study(x, g, pay, original)
    assert deck == fs.rb.report("conditional_rank")["deck"]
    design = pay, options[2]
    parts = []
    models = {}
    diagnostics = {}
    for j, (name, f, r) in enumerate(zip(names, folds, ref, strict=True)):
        plans = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f)]
        out, models[name], diagnostics[name] = apply(
            args, cell, design, plans, z["panels"][1, j], r, z["paid"], z["dev"][1, j], j == 0
        )
        parts.append((r, out))
        print(name, ps.po.paired(y, slice(None), r, out[0]), flush=True)
    result = ps.evaluate(args, folds, names, parts, NAMES)
    combined = st.pooled(x, y, g, cell, folds, parts, NAMES)
    r = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    pred, w, test = apply(
        args,
        cell,
        design,
        [(np.arange(n), np.arange(n, len(g)))],
        z["base"][1],
        r,
        z["rows"],
        z["full"][1],
        False,
    )
    hit = pred[:, n:] >= 0.5
    flip = hit != (r[n:] >= 0.5)
    test.update(
        weights=w,
        up=(flip & hit).sum(1).tolist(),
        down=(flip & ~hit).sum(1).tolist(),
        new_vs_best=(flip & (hit != z["best"])).sum(1).tolist(),
        protected=(flip & z["locked"]).sum(1).tolist(),
    )
    result.update(
        protocol=PROTOCOL,
        panels=names,
        methods=NAMES,
        sources=sources,
        inner_seed=SEED,
        fits=models,
        diagnostics=diagnostics,
        pooled=combined,
        formal=test,
        repeated=fs.ub.jc.repeated(y, g, parts),
        coverage=fs.vt.coverage(args, folds[-2], ref, parts),
        limits="Dependence model for the conditional scores only. Marginal models nested by booking. Formal decisions are unscored.",
    )
    print(w, combined["near64"]["mixture"], test["new_vs_best"], flush=True)
    (cv.REPORT / "threshold_dependence.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
