"""Learn a per-passenger spatial spread while preserving the integrated starboard effect."""

import json
import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from experiments.local_d15 import adjacent_covariance as ac, joint_peak as jp
from experiments.local_d15.joint_peak import cv, lin, pc, sc, ss, tw

PROTOCOL = "ce6cefff"
MODES = {"area": (1, -1), "width": (1, 0), "height": (0, -1), "joint": (0, 0)}
NAMES = tuple(MODES)


def design(x, g, zero):
    no_pay = np.zeros(len(g))
    no_pay[zero] = 1
    cold = x.CryoSleep.map({"True": 1.0, "False": 0.0}).astype(float).fillna(0.5).to_numpy()
    age = x.Age.to_numpy(float)
    minor = np.where(np.isfinite(age), age < 18, 0.5)
    size = np.bincount(g)[g]
    assert set(np.unique(cold)) == {0.0, 0.5, 1.0}
    return np.c_[jp.geometry(x), 0.16 * (np.c_[no_pay, cold, minor, size > 1] - 0.5)]


def warp(d, geo, mode):
    width, height = mode
    z = geo[:, 3:] @ d[6:]
    c = jp.physical(d[:6])[2]
    scale = np.exp(-width * z)
    return np.c_[geo[:, :2] * np.exp(height * z[:, None]), c + (geo[:, 2] - c) * scale], scale


def effect(d, geo, other, mode):
    mapped, scale = warp(d, geo, mode)
    value, jac = jp.effect(d[:6], mapped, other)
    jac[:, 2] *= scale
    per_person = mode[0] * jac[:, 3] / 0.4 + mode[1] * value
    return value, np.c_[jac, geo[:, 3:] * per_person[:, None]]


def loss(theta, cuts, data, y, u, mode):
    a, b, p, z, gate, v = data
    d = theta[cuts[1] : cuts[2]]
    r = effect(d, p, False, mode)[1]
    s = effect(d, z, True, mode)[1]
    # Only the first two columns multiply amplitudes. Use the rest solely as score derivatives.
    shape = slice(cuts[1] + 2, cuts[2])
    local = theta.copy()
    local[shape] = 0
    val, grad = lin.loss(local, cuts, (a, b, r, s, gate, v), y, u, "shared")
    grad[shape] += theta[shape]
    return val + 0.5 * theta[shape] @ theta[shape], grad


def check(geo):
    d = np.array([1.0, 1.3, 0.09, -0.13, -0.29, -0.37, 0.7, -0.1, -0.52, 0.28])
    maximum = 0.0
    for mode in MODES.values():
        for other in (False, True):
            _, jac = effect(d, geo, other, mode)
            for col, diff in enumerate(1.0e-5 * np.eye(len(d))):
                hi, lo = (effect(w, geo, other, mode)[0] for w in (d + diff, d - diff))
                maximum = max(maximum, float(np.max(abs((hi - lo) / 2.0e-5 - jac[:, col]))))
    assert maximum < 1.0e-6
    return maximum


def fit(data, y, u):
    a, b, _, _, z, _ = data
    cuts = np.cumsum([a.shape[1], b.shape[1], 10, z.shape[1]])
    theta = np.zeros(cuts[-1] + 1)
    theta[0], theta[-1] = -0.5, 1.0
    fee = slice(cuts[0] - 5, cuts[0])
    theta[fee] = [-0.6, 0.25, 0.25, -1, -1]
    theta[cuts[1] : cuts[1] + 2] = 1
    pos, neg = (0, None), (None, 0)
    h = np.log(2) / 0.4
    bounds = [(None, None)] * len(theta)
    bounds[fee] = [neg, pos, pos, neg, neg]
    bounds[cuts[1] : cuts[2]] = [pos, pos, (-2, 2), (-h, h), (-h, h), (-np.log(16), np.log(16))] + [
        (-2, 2)
    ] * 4
    bounds[-1] = pos
    for mode in MODES.values():
        res = minimize(
            loss,
            theta,
            args=(cuts, data, y, u, mode),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options=dict(ftol=1.0e-11, maxiter=1500, maxcor=25),
        )
        assert res.success, res.message
        b, c, d, e, r = np.split(res.x, cuts)
        yield (b, c, d[:6], e, r), d, mode


def panel(args, material, f, ref):
    x, y, g, ids = args
    m = int(f.max() + 1)
    pay, zero, arrays, rows, partial, geo = material
    a, b, _, _, z, v = arrays
    active, unpaid = np.flatnonzero(pay < len(y)), np.flatnonzero(zero < len(y))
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
    np.testing.assert_allclose(0.75 * origin[idx] + 0.25 * bill[idx], ref[idx], atol=1.0e-10, rtol=0)
    cv.equal(ref[people], origin[people])
    raw = np.full((len(MODES), len(y)), np.nan)
    effects = []
    for k in range(m):
        t, q = active[f[pay[active]] != k], active[f[pay[active]] == k]
        r, w = unpaid[f[people] != k], unpaid[f[people] == k]
        ask = f[rows] == k
        assert not np.intersect1d(g[np.r_[pay[t], zero[r]]], g[: len(y)][f == k]).size
        data = (a[t], b[r], geo[pay[t]], geo[zero[r]], z[t], v[t])
        for j, (params, d, mode) in enumerate(fit(data, y[pay[t]], y[zero[r]])):
            mapped = warp(d, geo, mode)[0]
            pred = jp.predict(params, arrays, mapped, pay, zero, rows, partial, q, w, ask)
            raw[j, pay[q]], raw[j, rows[ask]], raw[j, zero[w]] = pred
            if j == 0:
                effects.append((0.16 * d[6:]).round(5).tolist())
        print(m, k, effects[-1], flush=True)
    result = np.tile(ref, (len(MODES), 1))
    native = {}
    prior = json.loads((cv.REPORT / "joint_peak.json").read_text())["native"][str(m)]
    for name, i in (("paid", idx), ("nonpayer", people)):
        result[:, i] = 0.75 * origin[i] + 0.25 * raw[:, i]
        p = raw[:, i].clip(1.0e-12, 1 - 1.0e-12)
        ll = np.log(np.where(y[i], p, 1 - p)).sum(1)
        ok = ((p >= 0.5) == y[i]).sum(1)
        assert ok[-1] == prior[name]["correct"][1]
        native[name] = dict(n=len(i), correct=ok.tolist(), log_gain_vs_joint=(ll - ll[-1]).round(4).tolist())
    assert np.isfinite(result).all()
    return (ref, result), effects, native


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    f, final, _, hashes = sc.inputs(y, g, ids)
    pay, zero, arrays = lin.design(x, g, ids)
    data, bank, rows, item = pc.inputs(x, g)
    rows = rows[rows < len(y)]
    cv.equal(bank, pay)
    geo = design(x, g, zero)
    error = check(geo)
    print("Derivative error", error, flush=True)
    material = pay, zero, arrays, rows, pc.partial_design(x, g, data, pay, rows, item), geo
    parts, profiles, native = [], {}, {}
    for m, ref in zip((6, 12), final[1:], strict=True):
        pair, profiles[m], native[m] = panel(args, material, f % m, ref)
        parts.append(pair)
    stats, ok = jp.ct.summarize(y, g, final, parts, ~np.isin(np.arange(len(y)), zero), NAMES)
    prior = json.loads((cv.REPORT / "joint_peak.json").read_text())["stats"]["joint"]
    for k in ("fixed", "harmed", "net_by_split"):
        cv.equal(stats["joint"][k], prior[k])
    np.testing.assert_allclose(
        stats["joint"]["by_split_log_gain"], prior["by_split_log_gain"], atol=0.001, rtol=0
    )
    support = ac.unanimous(y, g, ids, f, parts, NAMES)
    a = support[NAMES[0]]
    keep = ok and min(np.subtract(a["repaired"], a["broken"])) > 0
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        derivative_error=error,
        terms=["no_positive", "cold", "minor", "party"],
        log_width_changes=profiles,
        order=NAMES,
        native=native,
        stats=stats,
        consensus=support,
        advance=bool(keep),
        limits="Recurring development data. Selection was informed by aggregate error profiles.",
    )
    (cv.REPORT / "passenger_spread.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
