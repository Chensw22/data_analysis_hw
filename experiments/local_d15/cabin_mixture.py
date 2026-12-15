"""Check partial exposure to the starboard effect with whole orders left out."""

import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, ndtr
from threadpoolctl import threadpool_limits
from experiments.local_d15 import joint_peak as jp, adjacent_covariance as ac
from experiments.local_d15.joint_peak import cv, lin, pc, sc, ss, tw

PROTOCOL = "fd488b91"
NAMES = ("estimated", "continuous", "mixture", "frozen")


def spatial(geo, d, free):
    # d[4] is the original shape parameter, fixed at zero for the Gaussian.
    _, _, c, h, _, ratio = jp.physical(d)
    t = (geo[:, 2] - c) / h
    w = np.exp(-0.5 * t * t) * geo[:, :2].sum(axis=1)
    deck = 3 * geo[:, :2] * (ratio if free else 1.0)
    offset = deck @ d[:2]
    return w, offset, t, deck, h


def partial(eta, sign, dist):
    w, offset, t, deck, h = dist
    z = sign[:, None] * (eta[:, None] + np.c_[w * offset, np.zeros_like(w), offset])
    value = ndtr(z)
    density = sign[:, None] * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
    return value, density


def response(eta, labels, dist, mix, gate=None, higher=None):
    w, d, t, deck, width = dist
    sign = 2.0 * labels - 1
    p, v = partial(eta, sign, dist)
    weights = np.c_[1 - mix + np.zeros_like(w), mix * (1 - w), mix * w]

    def total(z):
        return np.sum(weights * z, axis=1)

    if gate is not None:
        u, r = partial(eta + higher, sign, dist)
        shift = total(r) * gate
        tariff = gate * (1 - gate) * total(u - p)
        p = p + (u - p) * gate[:, None]
        v = v + (r - v) * gate[:, None]
    prob = total(p)
    assert (prob > 0).all()
    grad = total(v) / prob
    amplitude = ((1 - mix) * w * v[:, 0] + mix * w * v[:, 2]) / prob
    weight = ((1 - mix) * v[:, 0] * d + mix * (p[:, 2] - p[:, 1])) / prob
    slope = np.r_[
        deck.T @ amplitude,
        weight @ (w * t * 75 / width),
        weight @ (0.4 * w * t * t),
        0.0,
        0.5 * amplitude @ d if gate is None else 0.0,
    ]
    dm = np.sum(((1 - w) * p[:, 1] + w * p[:, 2] - p[:, 0]) / prob)
    terms = np.log(prob).sum(), grad, slope, dm
    if gate is None:
        return terms
    return *terms, tariff / prob, (shift / prob).sum()


def objective(theta, cuts, data, y, u):
    A, B, gp, gz, Z, V = data
    a, b, d, e, h = np.split(theta[:-1], cuts)
    mix = theta[-1]
    paid = response(A @ a, y, spatial(gp, d, False), mix, expit(V + Z @ e), 3 * h[0])
    free = response(B @ b, u, spatial(gz, d, True), mix)
    value = 0.5 * theta @ theta - paid[0] - free[0]
    grad = (
        theta
        - np.r_[
            A.T @ paid[1], B.T @ free[1], paid[2] + free[2], Z.T @ paid[4], 3 * paid[5], paid[3] + free[3]
        ]
    )
    return value, grad


def fit(data, y, u, check):
    base = jp.train(data, y, u)[1]
    cuts = np.cumsum([len(p) for p in base[:-1]])
    st = np.r_[np.concatenate(base), 0.0]
    bounds = [(None, None)] * len(st)
    pos, neg = (0, None), (None, 0)
    bounds[cuts[0] - 5 : cuts[0]] = [neg, pos, pos, neg, neg]
    h = np.log(2) / 0.4
    bounds[cuts[1] : cuts[2]] = [pos, pos, (-2, 2), (-h, h), (0, 0), (-np.log(16), np.log(16))]
    bounds[-2:] = [pos, (0, 1)]
    args = cuts, data, y, u
    before, old = jp.loss(st[:-1], *args)
    value, grad = objective(st, *args)
    keep = np.arange(len(old)) != cuts[1] + 4
    np.testing.assert_allclose(before, value, rtol=0, atol=1e-9)
    np.testing.assert_allclose(old[keep], grad[:-1][keep], rtol=0, atol=1e-8)
    err = 0.0
    if check:
        test = st.copy()
        test[-1] = 0.38
        basis = 1.0e-5 * np.eye(len(test))
        ix = [j for j in range(len(test)) if j != cuts[1] + 4]
        numeric = np.array(
            [
                (objective(test + basis[j], *args)[0] - objective(test - basis[j], *args)[0]) / 2.0e-5
                for j in ix
            ]
        )
        err = float(np.max(abs(numeric - objective(test, *args)[1][ix])))
        assert err < 1e-5, err

    def optimize(init, fixed=False):
        limits = bounds.copy()
        if fixed:
            limits[-1] = (1.0, 1.0)
        res = minimize(
            objective,
            init,
            args=args,
            jac=True,
            method="L-BFGS-B",
            bounds=limits,
            options=dict(maxiter=1500, maxcor=25, ftol=1.0e-11),
        )
        assert res.success, res.message
        return res

    forced = optimize(np.r_[st[:-1], 1.0], True)
    best = min((optimize(st), optimize(forced.x)), key=lambda z: z.fun)
    assert best.fun <= min(before, forced.fun) + 1e-6
    record = dict(
        fraction=float(best.x[-1]),
        gain=float(before - best.fun),
        unit_gain=float(before + 0.5 - forced.fun),
        gradient_error=err,
    )
    params = [np.split(v, cuts) for v in [best.x[:-1], st[:-1], forced.x[:-1]]]
    return params, record


def panel(args, material, f, ref):
    x, y, g, ids = args
    n = len(y)
    m = int(f.max() + 1)
    pay, zero, arrays, rows, partial_data, geo = material
    a, b, _, _, z, v = arrays
    active, unpaid = np.flatnonzero(pay < n), np.flatnonzero(zero < n)
    idx = np.sort(np.r_[pay[active], rows])
    people = zero[unpaid]
    if m == 6:
        shift, bill = ss.extras(x, y, g, ids, f)
        with np.load(cv.OUT / "replay.npz") as cache:
            origin = ss.assemble(cache, cache["bases"][1], cache["price"][1], shift, bill)[2]
    else:
        with np.load(tw.OUT / "replay.npz") as cache:
            bill, origin = cache["bill_estimate"], cache["neighbors"]
    cv.equal(np.flatnonzero(np.isfinite(bill)), idx)
    np.testing.assert_allclose(0.75 * origin[idx] + 0.25 * bill[idx], ref[idx], atol=1e-10, rtol=0)
    cv.equal(ref[people], origin[people])
    raw = np.full((len(NAMES), n), np.nan)
    details = []
    for k in range(m):
        t, q = active[f[pay[active]] != k], active[f[pay[active]] == k]
        r, w = unpaid[f[people] != k], unpaid[f[people] == k]
        ask = f[rows] == k
        assert not np.intersect1d(g[np.r_[pay[t], zero[r]]], g[:n][f == k]).size
        data = (a[t], b[r], geo[pay[t]], geo[zero[r]], z[t], v[t])
        params, record = fit(data, y[pay[t]], y[zero[r]], k == 0)
        details.append(record)
        loc = np.r_[pay[q], rows[ask], zero[w]]

        def predict(par, view):
            return np.concatenate(jp.predict(par, arrays, view, pay, zero, rows, partial_data, q, w, ask))

        for j, par in enumerate(params):
            mean = predict(par, geo)
            center = jp.physical(par[2])[2]
            neutral = geo.copy()
            neutral[:, :2] = 0
            peak = geo.copy()
            peak[:, 2] = center
            weight = spatial(geo[loc], par[2], False)[0]
            mixed = (1 - weight) * predict(par, neutral) + weight * predict(par, peak)
            np.testing.assert_allclose(mean[weight == 0], mixed[weight == 0], rtol=0, atol=1e-13)
            if j == 1:
                raw[3, loc] = mixed
            mix = (record["fraction"], 0.0, 1.0)[j]
            raw[j, loc] = (1 - mix) * mean + mix * mixed
        print(m, k, record, flush=True)
    result = np.tile(ref, (len(NAMES), 1))
    native = {}
    prior = json.loads((cv.REPORT / "joint_peak.json").read_text())["native"][str(m)]
    for name, i in (("paid", idx), ("nonpayer", people)):
        result[:, i] = 0.75 * origin[i] + 0.25 * raw[:, i]
        p = raw[:, i].clip(1e-12, 1 - 1e-12)
        ll = np.log(np.where(y[i], p, 1 - p)).sum(1)
        ok = ((p >= 0.5) == y[i]).sum(1)
        assert ok[1] == prior[name]["correct"][2]
        native[name] = dict(
            n=len(i), correct=ok.tolist(), log_gain_vs_continuous=(ll - ll[1]).round(5).tolist()
        )
    assert np.isfinite(result).all()
    return (ref, result), details, native


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    f, final, _, hashes = sc.inputs(y, g, ids)
    pay, zero, arrays = lin.design(x, g, ids)
    data, bank, rows, item = pc.inputs(x, g)
    rows = rows[rows < len(y)]
    cv.equal(pay, bank)
    material = pay, zero, arrays, rows, pc.partial_design(x, g, data, pay, rows, item), jp.geometry(x)
    parts, profiles, native = [], {}, {}
    for m, ref in zip((6, 12), final[1:], strict=True):
        pair, profiles[m], native[m] = panel(args, material, f % m, ref)
        parts.append(pair)
    stats, ok = jp.ct.summarize(y, g, final, parts, ~np.isin(np.arange(len(y)), zero), NAMES)
    prior = json.loads((cv.REPORT / "joint_peak.json").read_text())["stats"]["gaussian"]
    for key in ("fixed", "harmed", "net_by_split"):
        cv.equal(stats["continuous"][key], prior[key])
    np.testing.assert_allclose(
        stats["continuous"]["by_split_log_gain"], prior["by_split_log_gain"], atol=1e-5, rtol=0
    )
    support = ac.unanimous(y, g, ids, f, parts, NAMES)
    c = support[NAMES[0]]
    compare = [(p[1], p[:1]) for _, p in parts]
    relative = cv.up.sleep_propensity.assess(y, g, compare, NAMES[:1])[0]["estimated"]
    passed = (
        ok
        and min(np.subtract(c["repaired"], c["broken"])) > 0
        and min(np.subtract(relative["fixed"], relative["harmed"])) > 0
        and min(relative["by_split_log_gain"]) > 0
    )
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        profiles=profiles,
        order=NAMES,
        native=native,
        stats=stats,
        consensus=support,
        relative=relative,
        advance=bool(passed),
        limits="Previously inspected geometry and repeated development splits. The inferred mixture is a predictive hypothesis only.",
    )
    (cv.REPORT / "cabin_mixture.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
