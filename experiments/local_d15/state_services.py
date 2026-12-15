"""Estimate service-specific multipliers in the high state of the two-price model."""

import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, ndtr
from threadpoolctl import threadpool_limits
from experiments.local_d15 import scale_mix as sm
from experiments.local_d15.service_deflator import cv, tp, lin, ap, FEE

PROTOCOL = "7d23bcdd"
NAMES = ("services", "single", "pairs", "deflated")
GROUPS = (np.eye(5), np.ones((5, 1)), np.eye(2)[[0, 1, 1, 0, 0]], np.empty((5, 0)))


def loss(theta, data, group, sign=None):
    x, z, v, offset = data
    n = x.shape[1]
    cut = n + z.shape[1]
    b, e, h, d = np.split(theta, [n, cut, cut + 1])
    base = x @ b
    mult = np.exp(0.35 * (group @ d))
    costs = x[:, FEE] * np.exp(-offset[:, None])
    hi = base + 3 * h[0] + (costs * mult - x[:, FEE]) @ b[FEE]
    gate = v + z @ e
    if sign is None:
        return ndtr(base) * expit(-gate) + ndtr(hi) * expit(gate)
    low, dlo = lin.response(sign * base, False)
    high, dhi = lin.response(sign * hi, False)
    high += log_expit(gate)
    joint = np.logaddexp(low + log_expit(-gate), high)
    post = np.exp(high - joint)
    right = sign * post * dhi
    left = sign * (1 - post) * dlo
    grad = x.T @ (right + left)
    fees = costs.T @ right * mult
    grad[FEE] = x[:, FEE].T @ left + fees
    change = 0.35 * group.T @ (fees * b[FEE])
    all_grad = np.r_[grad, z.T @ (post - expit(gate)), 3 * right.sum(), change]
    return 0.5 * (theta @ theta) - joint.sum(), theta - all_grad


def check(theta, rows, group, sign):
    # Directional finite differences around a non-zero effect, in every parameter.
    short = tuple(a[::12] for a in rows)
    z = theta + 0.06 * np.sin(np.arange(len(theta)))

    def calc(b):
        return loss(b, short, group, sign[::12])

    step = 1e-5
    diff = np.array([(calc(z + u)[0] - calc(z - u)[0]) / (2 * step) for u in np.eye(len(z)) * step])
    err = np.max(np.abs(calc(z)[1] - diff))
    assert err < 2e-5, err
    return float(err)


def fit(start, material, t, y, q):
    X, Z, V, D = material

    def rows(r, price=False):
        return X[r], Z[r], V[r], D[r] if price else np.zeros(len(r))

    sign = 2.0 * y - 1
    p = [loss(start, rows(q), GROUPS[-1])]
    errors = []
    multipliers = []
    scales = np.ones(len(X))
    for j, group in enumerate(GROUPS):
        size = group.shape[1]
        initial = np.r_[start, np.zeros(size)]
        bounds = [(None, None)] * len(start)
        neg, pos = (None, 0), (0, None)
        s = X.shape[1] - 9
        bounds[s : s + 5] = [neg, pos, pos, neg, neg]
        bounds[-1] = pos
        bounds.extend([(-3, 3)] * size)
        train = rows(t, j == 3)
        errors.append(check(initial, train, group, sign))
        args = (train, group, sign)
        opt = minimize(
            loss,
            initial,
            args=args,
            jac=True,
            bounds=bounds,
            method="L-BFGS-B",
            options=dict(maxiter=1500, ftol=1e-11, maxcor=25),
        )
        assert opt.success and opt.fun <= loss(initial, *args)[0] + 1e-7, opt.message
        model = opt.x
        pred = loss(model, rows(q, j == 3), group)
        p.append(pred)
        mult = np.exp(0.35 * (group @ model[len(start) :]))
        if size:
            multipliers.append(mult.round(6).tolist())
        # Recompute each fitted component with an explicit high-state design.
        high = X[q].copy()
        if j == 3:
            scales = np.exp(-D)
        high[:, FEE] *= mult * scales[q, None]
        b, e, h = np.split(model[: len(start)], [X.shape[1], len(start) - 1])
        lo = X[q] @ b
        other = ndtr(lo) + expit(V[q] + Z[q] @ e) * (ndtr(high @ b + 3 * h[0]) - ndtr(lo))
        np.testing.assert_allclose(pred, other, atol=2e-12, rtol=0)
    return np.stack(p), dict(max_error=max(errors), multipliers=multipliers)


def unanimous(y, g, ids, f, inputs, idx, expected=197, names=NAMES):
    with np.load(tp.tw.OUT / "replay.npz") as z:
        votes = np.vstack(list(sm.vote_groups(z, y, g, ids, f).values()))
    valid = np.isfinite(votes)
    ok = (votes >= 0.5) == y
    error = ~(valid & ok).any(0)
    right = ~(valid & ~ok).any(0)
    cv.equal([len(votes), error.sum(), error[idx].sum()], [26, 674, expected])
    ret = {}
    assert all(len(p) == len(names) for _, p in inputs)
    for j, name in enumerate(names):
        hit = np.stack([(p[j] >= 0.5) == y for _, p in inputs])
        ret[name] = dict(repaired=hit[:, error].sum(1).tolist(), broken=(~hit[:, right]).sum(1).tolist())
    return ret


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    pay, _, arrays = lin.design(x, g, ids)
    a, _, r, _, z, v = arrays
    home = x.HomePlanet.to_numpy()[pay]
    assert np.isin(home, ["Earth", "Mars"]).all()
    material = (np.c_[a, r], z, v, ap.PEAK[(home == "Mars").astype(int)] / 1000)
    f, final, _, hashes = tp.sc.inputs(y, g, ids)
    parts, bills, models = [], [], {}
    for m, ref in zip((6, 12), final[1:], strict=True):
        pair, bill, model = tp.panel(args, pay, arrays, material, f % m, ref, fit, NAMES)
        parts.append(pair)
        bills.append(bill)
        models[m] = model
    i = pay[pay < len(y)]
    stats, passed = tp.ct.summarize(y, g, final, parts, np.isin(np.arange(len(y)), i), NAMES)
    native, _ = cv.up.sleep_propensity.assess(y[i], g[i], bills, NAMES)
    for item in native.values():
        item["net_by_split"] = np.subtract(item["fixed"], item["harmed"]).tolist()
    counts = unanimous(y, g, ids, f, parts, i)
    main = native[NAMES[0]]
    strict = counts[NAMES[0]]
    advance = (
        passed
        and min(main["net_by_split"] + main["by_split_log_gain"]) > 0
        and min(np.subtract(strict["repaired"], strict["broken"])) > 0
    )
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        folds=[6, 12],
        n=len(i),
        fitted=list(NAMES[:3]),
        fees=ap.FEES,
        models=models,
        stats=stats,
        native=native,
        unanimous=counts,
        advance=bool(advance),
        limits="Repeated development splits, common errors used only for retrospective reporting. Service slopes can vary in the high state without changing registration effects.",
    )
    (cv.REPORT / "state_services.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("advance", advance, strict)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
