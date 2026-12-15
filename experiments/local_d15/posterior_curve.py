"""Propagate training uncertainty through both endpoints and the latent price probability."""

import json
import numpy as np
from scipy.special import expit, logit, roots_hermitenorm, ndtr
from threadpoolctl import threadpool_limits
from experiments.local_d15 import cabin_union as cu

cw, fs, ps, cv, rb = cu.cw, cu.fs, cu.ps, cu.cv, cu.rb
PROTOCOL = "23ab65db"
NAMES = ("posterior", "variance", "mean", "gate", "fisher")


def design(arrays):
    A, _, R, _, Z, V = arrays
    X = np.c_[A, R]
    M = np.zeros((len(A), 3, X.shape[1] + Z.shape[1] + 1))
    M[:, :2, : X.shape[1]] = X[:, None, :]
    M[:, 1, -1] = 3
    M[:, 2, X.shape[1] : -1] = Z
    return M, np.c_[np.zeros((len(V), 2)), V]


def derivatives(v, sign):
    """Per-row score and observed negative Hessian in the three linear predictors."""
    a, b, u = v.T
    L, lo_slope = ps.lin.response(sign * a, False)
    H, h = ps.lin.response(sign * b, False)
    t = expit(u + H - L)
    w = expit(u)
    grad = np.c_[(1 - t) * lo_slope * sign, t * h * sign, t - w]
    normal = np.c_[-lo_slope * sign, h * sign, np.ones(len(w))]
    Q = -(t * (1 - t))[:, None, None] * normal[:, :, None] * normal[:, None, :]
    Q[:, 0, 0] += (1 - t) * lo_slope * (lo_slope + sign * a)
    Q[:, 1, 1] += t * h * (h + sign * b)
    Q[:, 2, 2] += w * (1 - w)
    return grad, Q


def information(M, Q):
    U = M.reshape(-1, M.shape[2])
    return np.eye(U.shape[1]) + U.T @ (Q @ M).reshape(U.shape)


def project(M, H):
    chol = np.linalg.cholesky(H)
    L = np.linalg.solve(chol, M.reshape(-1, M.shape[2]).T).T.reshape(M.shape)
    return L @ L.swapaxes(1, 2)


def location(M, v, sign, check):
    score, Q = derivatives(v, sign)
    H = information(M, Q)
    # d logdet H = tr(H^-1 dH); contract each 3x3 block before the pullback.
    C = project(M, H)
    step = 1e-4
    trace = np.empty_like(score)
    for i, delta in enumerate(step * np.eye(3)):
        diff = derivatives(v + delta, sign)[1] - derivatives(v - delta, sign)[1]
        trace[:, i] = np.einsum("ijk,ijk->i", C, diff) / (2 * step)
    gradient = np.einsum("ijk,ij->k", M, trace)
    shift = -0.5 * np.linalg.solve(H, gradient)
    if check:
        for d in np.random.default_rng(20270421).normal(size=(2, len(shift))):
            d /= np.linalg.norm(d)
            G, T = [], []
            for s in [1, -1]:
                g, q = derivatives(v + s * step * (M @ d), sign)
                G.append(s * step * d - np.einsum("ijk,ij->k", M, g))
                T.append(2 * np.log(np.diag(np.linalg.cholesky(information(M, q)))).sum())
            np.testing.assert_allclose((G[0] - G[1]) / (2 * step), H @ d, rtol=2e-6, atol=2e-5)
            np.testing.assert_allclose((T[0] - T[1]) / (2 * step), gradient @ d, rtol=1e-6, atol=2e-6)
    a, b, u = v.T
    p = ndtr(a) * expit(-u) + ndtr(b) * expit(u)
    Qf = np.zeros_like(Q)
    for s, mass in [(1, p), (-1, 1 - p)]:
        grad = derivatives(v, s)[0]
        Qf += mass[:, None, None] * grad[:, :, None] * grad[:, None, :]
    return H, shift, information(M, Qf)


def integrate(v, C, points=48):
    """Gaussian quadrature over the gate, conditional analytic probit integrals."""
    z, weight = roots_hermitenorm(points)
    weight /= weight.sum()
    var = C.diagonal(axis1=1, axis2=2)
    sd = np.sqrt(var[:, 2:])
    corr = C[:, :2, 2] / sd
    conditional = var[:, :2] - corr**2
    assert conditional.min() > -1e-10
    a, b = ndtr((v[:, :2, None] + corr[:, :, None] * z) / np.sqrt(1 + conditional[:, :, None])).transpose(
        1, 0, 2
    )
    w = expit(v[:, 2:] + sd * z)
    low, high = ndtr(v[:, :2] / np.sqrt(1 + var[:, :2])).T
    return np.stack([low, high, w @ weight, ((1 - w) * a + w * b) @ weight])


def raw(v):
    a, b = ndtr(v[:, :2]).T
    w = expit(v[:, 2])
    return np.stack([a, b, w, a + (b - a) * w])


def replay(pay, arrays, y, g, plans, rows, values, check):
    M, offset = design(arrays)
    active = pay[np.isin(pay, np.concatenate([q for _, q in plans]))]
    index = np.searchsorted(rows, active)
    cv.equal(rows[index], active)
    out = np.full((1 + len(NAMES), 4, len(active)), np.nan)
    checks = []
    for train, query in plans:
        assert train.max() < len(y) and not np.intersect1d(g[train], g[query]).size
        t = np.flatnonzero(np.isin(pay, train))
        q = np.flatnonzero(np.isin(pay, query))
        where = np.searchsorted(active, pay[q])
        assert np.isnan(out[:, :, where]).all()
        labels = y[pay[t]]
        coef = ps.lin.coefficients(t, ps.EMPTY, arrays, labels, ps.EMPTY, "separate")
        assert np.min(abs(coef[0][-5:])) > 1e-6 and coef[-1][0] > 1e-6
        v = M @ np.concatenate(coef) + offset
        base = raw(v[q])
        np.testing.assert_allclose(base, values[:, index[where]], atol=5e-13, rtol=0)
        H, shift, F = location(M[t], v[t], 2.0 * labels - 1, check)
        C = project(M[q], H)
        center = v[q] + M[q] @ shift
        mean = integrate(center, C)
        spread = integrate(v[q], C)
        gate = base.copy()
        gate[2] = spread[2]
        gate[3] = gate[0] + (gate[1] - gate[0]) * gate[2]
        out[:, :, where] = np.stack(
            [base, mean, spread, raw(center), gate, integrate(v[q], project(M[q], F))]
        )
        checks.append(
            [np.linalg.eigvalsh(H)[0], np.linalg.norm(shift), abs(mean - integrate(center, C, 96)).max()]
        )
    assert np.isfinite(out).all()
    return active, out, np.array(checks)


def bounded(cell, base, values, same):
    """Preserve every input outside the one-quarter bill component and its bounds."""
    a, b, w, m = values.transpose(1, 0, 2)
    alt = np.clip(w, a, b) if same else m
    estimate = base + 0.25 * (alt - m[0])
    return np.maximum(np.where(cell == 1, a, 0), np.minimum(b, estimate)).clip(1e-12, 1 - 1e-12)


def splits(f):
    return [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f)]


def current():
    args, cell, panels, folds, combined, pooled, sources, z = cw.references()
    x, y, g, ids = args
    cb = cw.oc.an.design(x, g, ids, cell)
    ref = np.stack([cu.predict(r, g, y, cb, splits(f))[0][0] for r, f in zip(combined, folds, strict=True)])
    p = cu.predict(pooled, g, y, cb, splits(folds[0]))[0][0]
    cv.equal(((p >= 0.5) == y).sum(), 7552)
    return args, cell, panels, folds, ref, p, sources, z


def assess(args, cell, panels, folds, parts, p, names):
    x, y, g, ids = args
    n = len(y)
    nr = cw.jc.nr
    near = nr.neighbors(x, g, cell, n)
    W, drop, _ = nr.weights(folds, g, near, n)
    bank = np.stack([np.vstack([a, b]) for a, b in parts], axis=1)

    def pool(w):
        return np.where(cell[:n] < 4, np.einsum("ijk,kj->ik", bank, w), bank[:, 0])

    def pairs(local):
        return {k: ps.po.paired(y, slice(None), local[0], v) for k, v in zip(names, local[1:], strict=True)}

    local = pool(W[:, 0])
    np.testing.assert_allclose(local[0], p, atol=1e-11, rtol=0)
    cv.equal(local[0] >= 0.5, p >= 0.5)
    result = ps.evaluate(args, folds, panels, parts, names)
    result.update(
        repeated=fs.ub.jc.repeated(y, g, parts),
        pooled=pairs(local),
        uniform=pairs(pool(W[:, 4])),
        omit={name: pairs(pool(drop[:, j])) for j, name in enumerate(panels)},
    )
    before = (bank[0] >= 0.5) == y
    result["shared"] = dict(
        all_wrong=int((~before.any(0)).sum()),
        all_right=int(before.all(0).sum()),
        repaired=[int((~before.any(0) & ((a >= 0.5) == y)).sum()) for a in local[1:]],
        harmed=[int((before.all(0) & ((a >= 0.5) != y)).sum()) for a in local[1:]],
    )
    result["intervals"] = {
        k: cv.up.sleep_propensity.assess(y, u, [(local[0], local[1:])], names)[0]
        for k, u in (("orders", g[:n]), ("blocks", (g[:n] - 1) // 128))
    }
    result["verification"] = {}
    for h, k in enumerate(names, 1):
        if result["pooled"][k]["net"] <= 0:
            continue
        active, check, _, err, truth, digest = cw.jc.tp.pp.verify(ids, g, cell, folds, near, W[:, 0], bank[h])
        cv.equal(truth, y)
        np.testing.assert_allclose(check, local[h], atol=1e-11, rtol=0)
        cv.equal(check >= 0.5, local[h] >= 0.5)
        ix = np.flatnonzero((check >= 0.5) != (p >= 0.5))
        result["verification"][k] = dict(
            source=digest,
            max_error=err,
            n=int(active.sum()),
            changed=ids[ix].tolist(),
            before=p[ix].tolist(),
            after=check[ix].tolist(),
            support=before[:, ix].sum(0).tolist(),
        )
    return result


def supported(result, history, key):
    CIs = [result["order"], result["block"], *result["intervals"].values()]
    return bool(
        result["positive"]
        and result["pooled"][key]["net"] > 0
        and min(item[key]["net"] for item in result["omit"].values()) > 0
        and min(item[key][k][1] for item in CIs for k in ("net", "log_gain")) > 0
        and min(u["net"] for u in history[key]["folds"]) >= 0
        and history[key]["supported"]
    )


def history(args, cell, z, design):
    _, y, g, ids = args
    n = len(y)
    f = z["fold"]
    before = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    plans = []
    for k, t, q, extra in rb.me.plans(ids[:n]):
        ask = np.r_[q, extra]
        cv.equal(np.sort(ask), np.flatnonzero(f == k))
        plans.append((t, ask))
    plans.append((np.arange(n), np.arange(n, len(g))))
    i, values, checks = replay(*design, y, g, plans, z["rows"], z["full"][1], False)
    adjusted = bounded(cell[i], z["base"][1, i], values, False)
    np.testing.assert_allclose(adjusted[0], before[i], rtol=0, atol=1e-12)
    backup = z["best"] & ~cw.ns.checked("location_veto", 74, ids[n:], z["best"])
    history = {}
    for key, a in zip(NAMES, adjusted[1:], strict=True):
        new = before.copy()
        new[i] = a
        history[key] = cw.jc.bh.stats(y, g, f, before, new, z, backup)
    return history, checks


def setup(args):
    x, _, g, ids = args
    pay, _, original = ps.lin.design(x, g, ids)
    opts, deck = fs.ub.jc.cr.study(x, g, pay, original)
    assert deck == rb.report("conditional_rank")["deck"]
    return pay, opts[2]


def run():
    args, cell, panels, folds, ref, p, sources, z = current()
    x, y, g, ids = args
    design = setup(args)
    prior = fs.references()[4]
    baseline = cw.jc.tp.recalculate(args, cell, panels, folds, prior, z, rb.report("threshold_dependence"))[
        0
    ][4]
    parts, native, checks = [], {}, []
    for j, (name, r, f) in enumerate(zip(panels, ref, folds, strict=True)):
        i, values, test = replay(*design, y, g, splits(f), z["paid"], z["dev"][1, j], j == 0)
        checks.append(test)
        old, *alts = bounded(cell[i], z["panels"][1, j, i], values, True)
        np.testing.assert_allclose(old, baseline[j, i], atol=1e-12, rtol=0)
        out = np.tile(r, (len(NAMES), 1))
        out[:, i] = expit(logit(r[i]) + logit(np.stack(alts)) - logit(old))
        assert ((out > 0) & (out < 1)).all()
        parts.append((r, out))
        m = values[:, 3].clip(1e-12, 1 - 1e-12)
        native[name] = {
            key: ps.po.paired(y[i], slice(None), m[0], a) for key, a in zip(NAMES, m[1:], strict=True)
        }
        print(name, ps.po.paired(y, slice(None), r, out[0]), test.max(0), flush=True)
    result = assess(args, cell, panels, folds, parts, p, NAMES)
    hist, more = history(args, cell, z, design)
    checks = np.vstack([*checks, more])
    result.update(
        protocol=PROTOCOL,
        sources=sources,
        methods=NAMES,
        panels=panels,
        native=native,
        history=hist,
        selected=supported(result, hist, NAMES[0]),
        n=len(i),
        fits=len(checks),
        min_eigenvalue=checks[:, 0].min(),
        max_mean_shift=checks[:, 1].max(),
        max_quadrature_gap=checks[:, 2].max(),
        limits="Gaussian approximation at an interior penalized mode. Development keeps the subsequent log-odds adjustments. Historical comparisons use the earlier independent model. All folds reuse labels across panels.",
    )
    print(result["pooled"], result["shared"], result["selected"], flush=True)
    (cv.REPORT / "posterior_curve.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
