"""Fit one starboard peak to the paid two-state and nonpayer probit responses."""

import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
from threadpoolctl import threadpool_limits
from experiments.local_d15 import cabin_transfer as ct
from experiments.local_d15.full_roster import cv, sc, ss, pc, lin, tw

PROTOCOL = "0326d7fc"
NAMES = ("joint", "gaussian", "equal", "paid_only", "nonpayer_only", "linear_nonpayer")
EMPTY = np.empty(0, int)


def geometry(x):
    assert "Transported" not in x
    right = x.Side.eq("S").fillna(False).to_numpy(bool)
    layers = np.array([right & x.Deck.eq(deck).fillna(False).to_numpy(bool) for deck in ("F", "G")])
    return np.c_[layers.T, x.CabinNumber.fillna(0).to_numpy()]


def physical(d):
    a, b, c, w, q, r = d
    return np.array([3 * a, 3 * b, 950 + 75 * c, 150 * np.exp(0.4 * w), 2 * np.exp(0.4 * q), np.exp(0.5 * r)])


def effect(d, geo, other):
    _, _, center, width, q, ratio = physical(d)
    t = (geo[:, 2] - center) / width
    u = abs(t) ** q
    weights = geo[:, :2] * (3 * np.exp(-0.5 * u) * (ratio if other else 1.0))[:, None]
    value = weights @ d[:2]
    scale = 0.5 * value * u
    # At the center use the symmetric derivative, including when the power is one.
    nt = np.where(t == 0, 1.0, t)
    jac = np.c_[
        weights,
        scale * q * 75 / (width * nt),
        0.4 * scale * q,
        -0.4 * scale * q * np.log(abs(nt)),
        0.5 * value * float(other),
    ]
    return value, jac


def loss(theta, cuts, data, labels, other):
    a, b, pt, pz, z, v = data
    sl = slice(cuts[1], cuts[2])
    d = theta[sl]
    R = effect(d, pt, False)[1]
    S = effect(d, pz, True)[1]
    # lin.loss expects a linear index. Only the first two columns are linear
    # amplitudes. Zeroing the four shape entries here makes J @ d the true
    # index, while J.T @ score still returns all six derivatives.
    local = theta.copy()
    shape = slice(cuts[1] + 2, cuts[2])
    local[shape] = 0
    val, grad = lin.loss(local, cuts, (a, b, R, S, z, v), labels, other, "shared")
    val += 0.5 * theta[shape] @ theta[shape]
    grad[shape] += theta[shape]
    return val, grad


def independent(b, s, y):
    D = np.c_[b, s]
    sign = 2.0 * y - 1

    def objective(p):
        ll, grad = lin.response(sign * (D @ p), False)
        return 0.5 * p @ p - ll.sum(), p - D.T @ (sign * grad)

    result = minimize(
        objective, np.zeros(D.shape[1]), jac=True, method="L-BFGS-B", options=dict(ftol=1e-11, maxiter=1000)
    )
    assert result.success
    return np.split(result.x, [b.shape[1]])


def train(data, y, u):
    a, b, _, _, z, _ = data
    cuts = np.cumsum([a.shape[1], b.shape[1], 6, z.shape[1]])
    theta = np.zeros(cuts[-1] + 1)
    theta[0] = -0.5
    theta[cuts[0] - 5 : cuts[0]] = [-0.6, 0.25, 0.25, -1, -1]
    theta[cuts[1] : cuts[1] + 2] = 1
    theta[-1] = 1
    bounds = [(None, None)] * len(theta)
    pos = (0, None)
    neg = (None, 0)
    bounds[cuts[0] - 5 : cuts[0]] = [neg, pos, pos, neg, neg]
    h = np.log(2) / 0.4
    bounds[cuts[1] : cuts[2]] = [pos, pos, (-2, 2), (-h, h), (-h, h), (-np.log(16), np.log(16))]
    bounds[-1] = pos
    result = []
    for fixed in (None, 4, 5):
        limit = bounds.copy()
        if fixed is not None:
            limit[cuts[1] + fixed] = (0, 0)
        opt = minimize(
            loss,
            theta,
            args=(cuts, data, y, u),
            jac=True,
            method="L-BFGS-B",
            bounds=limit,
            options=dict(ftol=1e-11, maxiter=1500, maxcor=25),
        )
        assert opt.success, opt.message
        result.append(np.split(opt.x, cuts))
    return result


def predict(p, arrays, geo, pay, zero, rows, partial, q, others, ask):
    b, c, d, e, h = p
    paid = effect(d, geo[pay], False)[0][:, None]
    vacant = effect(d, geo[zero[others]], True)[0]
    masked = effect(d, geo[rows], False)[0][:, None]
    tables = (*arrays[:2], paid, *arrays[3:])
    view = (partial[0], masked, *partial[2:])
    known, extra = pc.predict((b, np.ones(1), e, h), tables, q, view, ask, np.full(len(rows), np.nan))
    return known, extra[0], ndtr(arrays[1][others] @ c + vacant)


def panel(args, material, f, ref):
    x, y, g, ids = args
    n = len(y)
    count = int(f.max() + 1)
    pay, zero, arrays, rows, partial, geo = material
    A, B, R, S, Z, V = arrays
    active = np.flatnonzero(pay < n)
    other = np.flatnonzero(zero < n)
    idx = np.sort(np.r_[pay[active], rows])
    people = zero[other]
    pred = np.full((4, n), np.nan)
    details = []
    if count == 6:
        shift, bill = ss.extras(x, y, g, ids, f)
        with np.load(cv.OUT / "replay.npz") as z:
            origin = ss.assemble(z, z["bases"][1], z["price"][1], shift, bill)[2]
    else:
        with np.load(tw.OUT / "replay.npz") as z:
            bill, origin = z["bill_estimate"], z["neighbors"]
    for k in range(count):
        t, q = active[f[pay[active]] != k], active[f[pay[active]] == k]
        v, w = other[f[zero[other]] != k], other[f[zero[other]] == k]
        ask = f[rows] == k
        train_rows = np.r_[pay[t], zero[v]]
        assert not np.intersect1d(g[train_rows], g[:n][f == k]).size
        base = lin.coefficients(t, EMPTY, arrays, y[pay[t]], EMPTY, "separate")
        known, extra = pc.predict(base, arrays, q, partial, ask, np.full(len(rows), np.nan))
        c, d = independent(B[v], S[v], y[zero[v]])
        pred[0, pay[q]], pred[0, rows[ask]] = known, extra[0]
        pred[0, zero[w]] = ndtr(B[w] @ c + S[w] @ d)
        data = (A[t], B[v], geo[pay[t]], geo[zero[v]], Z[t], V[t])
        fits = train(data, y[pay[t]], y[zero[v]])
        details.append([physical(p[2]).round(5).tolist() for p in fits])
        for j, params in enumerate(fits, 1):
            result = predict(params, arrays, geo, pay, zero, rows, partial, q, w, ask)
            pred[j, pay[q]], pred[j, rows[ask]], pred[j, zero[w]] = result
        print(count, k, np.round(details[-1][0], 2), flush=True)
    cv.equal(np.flatnonzero(np.isfinite(bill)), idx)
    np.testing.assert_allclose(pred[0, idx], bill[idx], rtol=0, atol=1e-10)
    np.testing.assert_allclose(0.75 * origin[idx] + 0.25 * pred[0, idx], ref[idx], rtol=0, atol=1e-10)
    cv.equal(origin[people], ref[people])
    result = np.tile(ref, (len(NAMES), 1))
    result[:3, idx] = 0.75 * origin[idx] + 0.25 * pred[1:, idx]
    result[:3, people] = 0.75 * ref[people] + 0.25 * pred[1:, people]
    result[3, idx] = result[0, idx]
    result[4, people] = result[0, people]
    result[5, people] = 0.75 * ref[people] + 0.25 * pred[0, people]
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result[3] + result[4], result[0] + ref, atol=1e-14, rtol=0)
    native = {}
    for name, i in (("paid", idx), ("nonpayer", people)):
        p = pred[:, i].clip(1e-12, 1 - 1e-12)
        ll = np.log(np.where(y[i], p, 1 - p)).sum(1)
        native[name] = dict(
            n=len(i),
            correct=((p >= 0.5) == y[i]).sum(1).tolist(),
            log_gain=(ll - ll[0]).round(4).tolist(),
            mean_absolute_change=np.mean(abs(p - p[0]), axis=1).round(6).tolist(),
        )
    return (ref, result), details, native


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    n = len(y)
    f, final, _, hashes = sc.inputs(y, g, ids)
    pay, zero, arrays = lin.design(x, g, ids)
    data, bank, rows, item = pc.inputs(x, g)
    rows = rows[rows < n]
    cv.equal(pay, bank)
    assert ((pay < n).sum(), (zero < n).sum(), len(rows)) == (3200, 1777, 368)
    material = (pay, zero, arrays, rows, pc.partial_design(x, g, data, pay, rows, item), geometry(x))
    profiles = {}
    native = {}
    parts = []
    for m, ref in zip((6, 12), final[1:], strict=True):
        pair, profiles[m], native[m] = panel(args, material, f % m, ref)
        parts.append(pair)
    stats, ok = ct.summarize(y, g, final, parts, ~np.isin(np.arange(n), zero), NAMES)
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        parameters=["F", "G", "center", "width", "power", "nonpayer_ratio"],
        models=NAMES[:3],
        profiles=profiles,
        native_order=["independent", *NAMES[:3]],
        native=native,
        stats=stats,
        advance=ok,
        limits="Development results. Previous outcome profiles informed the choice of peak shape and scale.",
    )
    (cv.REPORT / "joint_peak.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
