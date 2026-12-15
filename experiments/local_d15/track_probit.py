"""Conditional probit likelihood over two deck tracks, with complete held bookings masked."""

import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, expit
from threadpoolctl import threadpool_limits

from experiments.local_d15 import rounded_rank as rr, cabin_transfer as ct
from experiments.local_d15.full_roster import cv, ss, sc, lin, tw

PROTOCOL = "736d9b8e"
NAMES = ("conditional", "update_only", "no_labels_at_prediction", "individual")
EMPTY = np.empty(0, int)


def context(g, pay, arrays):
    config = json.loads((rr.dp.REPORT / "deck_calibration.json").read_text())["settings"]
    blocks = []
    logits = np.full(len(pay), np.nan)
    for h, i, groups, _, L, _, u, r, deck in rr.visible():
        cv.equal(groups, g[i])
        order = np.argsort(L, kind="stable")
        j = np.searchsorted(pay, i[order])
        cv.equal(pay[j], i[order])
        cfg = config[h]
        p = np.bincount(deck) / len(deck)
        obs = (1 - cfg["error"]) * np.eye(3)[deck[order]] + cfg["error"] * p[deck[order], None]
        keep = np.r_[0.0, np.exp(-np.diff(L[order]) / cfg["width"])]
        blocks.append((j, p, obs, keep))
        logits[j] = (u + cfg["bias"] + r * cfg["scale"])[order]
    cv.equal(np.sort(np.concatenate([t[0] for t in blocks])), np.arange(len(pay)))
    ctx = EMPTY, blocks
    w = expit(logits)
    _, check = rr.dp.partition(ctx, 1 - w, w)
    A, _, R, _, Z, V = arrays
    np.testing.assert_allclose(w.clip(1e-6, 1 - 1e-6), expit(Z[:, -2] / 0.3), rtol=0, atol=1e-10)
    np.testing.assert_allclose(check.clip(1e-6, 1 - 1e-6), expit(V), rtol=0, atol=1e-10)
    return np.c_[A, R], Z, V, ctx, logits


def loss(theta, material, t, labels, return_weights=False):
    x, z, _, ctx, prior = material
    a = x.shape[1]
    score = x[t] @ theta[:a]
    sign = 2.0 * labels - 1.0
    low, dl = lin.response(sign * score, False)
    high, dh = lin.response(sign * (score + 3 * theta[-1]), False)
    w = expit(prior + z @ theta[a:-1])
    baseline, before = rr.dp.partition(ctx, 1 - w, w)
    # One common factor per labeled row prevents underflow in both emissions.
    shift = np.maximum(high, low)
    u, v = 1 - w, w.copy()
    u[t] *= np.exp(low - shift)
    v[t] *= np.exp(high - shift)
    joint, post = rr.dp.partition(ctx, u, v)
    if return_weights:
        return before, post
    ll = joint - baseline + shift.sum()
    d1 = sign * post[t] * dh
    d0 = sign * (1 - post[t]) * dl
    grad = np.r_[x[t].T @ (d1 + d0), z.T @ (post - before), 3 * d1.sum()]
    return 0.5 * theta @ theta - ll, theta - grad


def fit(material, t, labels, start):
    x, _, _, _, _ = material
    cut = x.shape[1] - 4
    bounds = [(None, None)] * len(start)
    bounds[cut - 5 : cut] = [(None, 0), (0, None), (0, None), (None, 0), (None, 0)]
    bounds[-1] = (0, None)
    args = (material, t, labels)
    opt = minimize(
        loss,
        start,
        args=args,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options=dict(ftol=1e-11, maxcor=25, maxiter=1500),
    )
    improvement = loss(start, *args)[0] - opt.fun
    assert opt.success and improvement >= -1e-8, opt.message
    return opt.x, float(improvement)


def forecasts(theta, material, t, labels, q):
    assert not np.intersect1d(t, q).size
    X, Z, V, _, _ = material
    a = X.shape[1]
    score = X[q] @ theta[:a]
    lower = ndtr(score)
    delta = ndtr(score + 3 * theta[-1]) - lower
    other, posterior = loss(theta, material, t, labels, True)
    single = expit(V[q] + Z[q] @ theta[a:-1])
    return lower + delta * np.stack([posterior[q], other[q], single])


def compare(start, material, t, labels, q):
    params, gain = fit(material, t, labels, start)
    update, _, base = forecasts(start, material, t, labels, q)
    conditional, unlabelled, individual = forecasts(params, material, t, labels, q)
    predictions = np.stack([base, conditional, update, unlabelled, individual])
    return predictions, dict(training_gain=round(gain, 5), gap=round(float(params[-1] * 3), 5))


def panel(args, pay, arrays, material, f, ref, evaluate, names):
    x, y, g, ids = args
    count = int(f.max() + 1)
    i = np.flatnonzero(pay < len(y))
    rows = pay[i]
    cv.equal(i, np.arange(3200))
    if count == 6:
        shift, bill = ss.extras(*args, f)
        with np.load(cv.OUT / "replay.npz") as z:
            origin = ss.assemble(z, z["bases"][1], z["price"][1], shift, bill)[2]
    else:
        with np.load(tw.OUT / "replay.npz") as z:
            origin, bill = z["neighbors"], z["bill_estimate"]
    p = np.full((1 + len(names), len(rows)), np.nan)
    fits = []
    for k in range(count):
        t, q = i[f[rows] != k], i[f[rows] == k]
        assert not np.intersect1d(g[pay[t]], np.r_[g[: len(y)][f == k], g[len(y) :]]).size
        labels = y[pay[t]]
        b, d, e, h = lin.coefficients(t, EMPTY, arrays, labels, EMPTY, "separate")
        assert len(d) == 4 and len(b) + len(d) == material[0].shape[1]
        start = np.r_[b, d, e, h]
        p[:, q], info = evaluate(start, material, t, labels, q)
        fits.append(info)
        print(count, k, fits[-1], flush=True)
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p[0], bill[rows], atol=1e-10, rtol=0)
    mixed = 0.75 * origin[rows] + 0.25 * p
    np.testing.assert_allclose(mixed[0], ref[rows], atol=1e-10, rtol=0)
    result = np.tile(ref, (len(names), 1))
    result[:, rows] = mixed[1:]
    # Machine precision can round an extreme normal CDF to zero or one.
    native = np.clip(p, 1e-12, 1 - 1e-12)
    return (ref, result), (native[0], native[1:]), fits


def run(evaluate=compare, names=NAMES, protocol=PROTOCOL, filename="track_probit.json"):
    args = cv.b.load_manifest()
    x, y, g, ids = args
    pay, _, arrays = lin.design(x, g, ids)
    f, final, _, hashes = sc.inputs(y, g, ids)
    material = context(g, pay, arrays)
    parts, bills, fits = [], [], {}
    for m, ref in zip([6, 12], final[1:], strict=True):
        part, bill, fits[m] = panel(args, pay, arrays, material, f % m, ref, evaluate, names)
        parts.append(part)
        bills.append(bill)
    i = pay[pay < len(y)]
    stats, ok = ct.summarize(y, g, final, parts, np.isin(np.arange(len(y)), i), names)
    native, _ = cv.up.sleep_propensity.assess(y[i], g[i], bills, names)
    primary = native[names[0]]
    passed = bool(ok and min(primary[k][0] for k in ("net", "log_gain")) > 0)
    report = dict(
        protocol=protocol,
        sources=hashes,
        n=len(i),
        fits=fits,
        stats=stats,
        native=native,
        advance=passed,
        limits="The labeled training orders alone contribute outcome likelihoods. This development comparison uses the same passenger labels in both outer splits.",
    )
    (cv.REPORT / filename).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
