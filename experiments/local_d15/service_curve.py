"""Constrain each of five services to a monotone curve in the two-state probit model."""

import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, ndtr
from threadpoolctl import threadpool_limits
from experiments.local_d15.full_roster import sc, ss, pc, lin, tw, cv

LEVELS = np.array([0.0, 0.1, 0.5, 1.5]) * 3
PENALTY = (16, 4, 64)
NAMES = ("curve", "flexible", "stiff")
BLANK = np.empty(0, int)


def basis(x):
    a = np.maximum(x[..., None] - LEVELS, 0.0)
    return a - np.pad(a[..., 1:], [(0, 0)] * x.ndim + [(0, 1)])


def design(a):
    v = basis(a[:, -5:])
    np.testing.assert_allclose(v.sum(-1), a[:, -5:], atol=1e-12, rtol=0)
    return np.column_stack([a[:, :-5], v.reshape(len(a), -1)])


def objective(theta, cut, arrays, labels, penalty):
    val, grad = lin.loss(theta, cut, arrays, labels, BLANK, "separate")
    sl = slice(cut[0] - 20, cut[0])
    b = theta[sl].reshape(5, 4)
    z = grad[sl].reshape(5, 4)
    diff = np.diff(b, axis=1)
    val += 0.5 * (penalty * np.sum(diff**2) - np.sum(b[:, 1:] ** 2))
    z[:, 1:] -= b[:, 1:]
    z[:, 1:] += penalty * diff
    z[:, :-1] -= penalty * diff
    return val, grad


def fit(arrays, t, y):
    b, d, e, h = lin.coefficients(t, BLANK, arrays, y, BLANK, "separate")
    start = np.r_[b[:-5], np.repeat(b[-5:], 4), d, e, h]
    A, B, R, S, Z, V = arrays
    train = (design(A[t]), B[:0, :0], R[t], S[:0], Z[t], V[t])
    cut = np.cumsum([m.shape[1] for m in (train[0], train[1], train[2], train[4])])
    bounds = [(None, None)] * len(start)
    for j in range(5):
        off = cut[0] - 20 + 4 * j
        bounds[off : off + 4] = ([(0, None)] if j in (1, 2) else [(None, 0)]) * 4
    bounds[-1] = (0, None)

    def parts(theta):
        a, _, r, z, gap = np.split(theta, cut)
        return a, r, z, gap

    out = [parts(start)]
    for strength in PENALTY:
        args = (cut, train, y, strength)
        opt = minimize(
            objective,
            start,
            jac=True,
            args=args,
            bounds=bounds,
            method="L-BFGS-B",
            options=dict(maxiter=1500, ftol=1e-11, maxcor=25),
        )
        assert opt.success and opt.fun <= objective(start, *args)[0] + 1.0e-7, opt.message
        out.append(parts(opt.x))
    return out


def predict(params, arrays, q, partial, ask):
    coef, d, e, h = params
    A, _, R, _, Z, V = arrays
    paid, space, context, service, donors = partial

    def prob(eta, gate):
        return ndtr(eta) * (1 - gate) + ndtr(eta + 3 * h[0]) * gate

    known = prob(design(A[q]) @ coef + R[q] @ d, expit(V[q] + Z[q] @ e))
    lo = design(paid) @ coef + space @ d
    split = context.shape[1]
    look = V + Z[:, split:] @ e[split:]
    bias = context @ e[:split]
    out = np.full(len(ask), np.nan)
    slopes = coef[-20:].reshape(5, 4)
    for donor, rows, w, _, cost in donors:
        sel = ask[rows]
        i = rows[sel]
        changes = np.einsum("ijl,il->ij", basis(0.003 * cost[sel]), slopes[service[i]])
        grid = prob(lo[i, None] + changes, expit(bias[i, None] + look[donor]))
        out[i] = np.einsum("ij,ij->i", w[0, sel], grid)
    return known, out[ask]


def evaluate(args, f, ref, material):
    x, y, g, ids = args
    n = len(y)
    pay, rows, arrays, partial = material
    full = np.flatnonzero(pay < n)
    data = np.full((4, n), np.nan)
    slopes = []
    for k in np.unique(f):
        t, q = full[f[pay[full]] != k], full[f[pay[full]] == k]
        assert not np.intersect1d(g[pay[t]], g[:n][f == k]).size
        ask = f[rows] == k
        params = fit(arrays, t, y[pay[t]])
        slopes.append([3 * p[0][-20:].reshape(5, 4) for p in params])
        for j, coef in enumerate(params):
            data[j, pay[q]], data[j, rows[ask]] = predict(coef, arrays, q, partial, ask)
    count = int(f.max() + 1)
    if count == 6:
        shift, old = ss.extras(*args, f)
        with np.load(cv.OUT / "replay.npz") as z:
            reference = ss.assemble(z, z["bases"][1], z["price"][1], shift, old)[2:]
    else:
        with np.load(tw.OUT / "replay.npz") as z:
            old = z["bill_estimate"]
            reference = np.stack([z["neighbors"], z["combined"]])
    np.testing.assert_allclose(reference[1], ref, atol=1.0e-10, rtol=0)
    np.testing.assert_allclose(data[0], old, atol=1.0e-10, rtol=0, equal_nan=True)
    mask = np.isfinite(old)
    assert len(full) == 3200 and len(rows) == 368 and mask.sum() == 3568
    assert np.isfinite(data[:, mask]).all()
    result = np.tile(ref, (3, 1))
    result[:, mask] = 0.75 * reference[0, mask] + 0.25 * data[1:, mask]
    print(count, ((result >= 0.5) == y).sum(1), flush=True)
    return (ref, result), data, np.mean(slopes, axis=0).round(6).tolist()


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    n = len(y)
    f, final, _, hashes = sc.inputs(y, g, ids)
    pay, _, arrays = lin.design(x, g, ids)
    data, bank, rows, svc = pc.inputs(x, g)
    rows = rows[rows < n]
    cv.equal(pay, bank)
    partial = pc.partial_design(x, g, data, pay, rows, svc)
    cv.equal(partial[0][np.arange(len(rows)), svc[rows] - 5], np.zeros(len(rows)))
    material = (pay, rows, arrays, partial)
    splits = []
    bills = []
    curves = {}
    for count, p in zip([6, 12], final[1:], strict=True):
        pair, est, curves[count] = evaluate(args, f % count, p, material)
        splits.append(pair)
        bills.append(est)
    stats, ok = cv.up.sleep_propensity.assess(y, g, splits, NAMES)
    miss = np.isin(np.arange(n), rows)
    active = np.isfinite(bills[0][0])
    home = data[1][:n]
    for j, key in enumerate(NAMES):
        p = np.stack([v[j] for _, v in splits])
        net = ((p >= 0.5) == y).astype(int) - ((final[1:] >= 0.5) == y)
        native = np.stack([((b[j + 1] >= 0.5) == y).astype(int) - ((b[0] >= 0.5) == y) for b in bills])
        stats[key]["net_by_split"] = net.sum(1).tolist()
        stats[key]["native_net"] = native.sum(1).tolist()
        stats[key]["common_fixed"] = int(((net > 0).all(0)).sum())
        groups = {}
        for h, label in enumerate(["Earth", "Mars"]):
            for flag, kind in enumerate(["complete", "partial"]):
                k = active & (miss == flag) & (home == h)
                groups[label + "_" + kind] = dict(
                    n=int(k.sum()), net=net[:, k].sum(1).tolist(), native=native[:, k].sum(1).tolist()
                )
        cv.equal(net.sum(1), np.sum([r["net"] for r in groups.values()], 0))
        stats[key]["groups"] = groups
    a = stats[NAMES[0]]
    advances = ok and min(a["net_by_split"]) > 0 and min(a["by_split_log_gain"]) > 0
    report = dict(
        protocol="58b46ac8",
        sources=hashes,
        breaks=[100, 500, 1500],
        penalties=PENALTY,
        curve_order=("straight", *NAMES),
        mean_slopes_per_1000=curves,
        results=stats,
        advance=bool(advances),
        limits="Development splits share outcomes. Only the auxiliary charge estimate changes, including integration over candidate costs for one missing charge.",
    )
    (cv.REPORT / "service_curve.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
