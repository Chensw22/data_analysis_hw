"""Change the scoring rule for two separate probits; compare on identical held bookings."""

import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logit, ndtr
from threadpoolctl import threadpool_limits
from experiments.local_d15 import (
    adjacent_covariance as ac,
    fresh_assess as fa,
    joint_peak as jp,
    linear_location as lin,
    panel_overlap as po,
    partial_charge as pc,
    route_blend as rb,
    route_within as rw,
    twelvefold as tw,
)

cv = lin.cv
PROTOCOL = "c66132a1"
RULES = ("spherical", "brier", "half_log")
NAMES = (*RULES, "paid_only", "nonpayer_only")
EMPTY = np.empty(0, int)


def scoring(ll, rule):
    """Return loss and derivative with respect to negative log probability."""
    q = np.exp(ll)
    r = -np.expm1(ll)
    if rule == "brier":
        return 2 * r * r, 4 * q * r
    norm = np.hypot(q, r)
    value = np.sqrt(2) * (1 - q / norm)
    weight = np.sqrt(2) * q * r / norm**3
    if rule == "half_log":
        return 0.5 * (value - ll), 0.5 * (weight + 1)
    assert rule == "spherical"
    return value, weight


def loss(theta, rule, X, sign, Z=None, V=None):
    d = X.shape[1]
    eta = X @ theta[:d]
    low, dl = lin.response(sign * eta, False)
    if Z is None:
        value, weight = scoring(low, rule)
        grad = X.T @ (sign * dl * weight)
    else:
        gate = V + Z @ theta[d:-1]
        high, dh = lin.response(sign * (eta + 3 * theta[-1]), False)
        upper = high + log_expit(gate)
        ll = np.logaddexp(low + log_expit(-gate), upper)
        post = np.exp(upper - ll)
        value, weight = scoring(ll, rule)
        top = sign * post * dh
        slope = sign * (1 - post) * dl + top
        grad = np.r_[X.T @ (slope * weight), Z.T @ ((post - expit(gate)) * weight), 3 * (top @ weight)]
    return 0.5 * (theta @ theta) + value.sum(), theta - grad


def refit(initial, rule, train, bounds, check):
    if check:
        rng = np.random.default_rng(20270312)
        at = initial + rng.normal(0, 0.01, len(initial))
        direction = rng.normal(size=len(initial))
        direction /= np.linalg.norm(direction)
        eps = 1e-5
        up, down = [loss(at + s * eps * direction, rule, *train)[0] for s in (1, -1)]
        np.testing.assert_allclose(
            (up - down) / (2 * eps), loss(at, rule, *train)[1] @ direction, atol=1e-6, rtol=1e-7
        )
        X, sign, *extra = train
        eta = X @ at[: X.shape[1]]
        p = ndtr(sign * eta)
        if extra:
            Z, V = extra
            p += expit(V + Z @ at[X.shape[1] : -1]) * (ndtr(sign * (eta + 3 * at[-1])) - p)
        direct = scoring(np.log(p.clip(1e-300, 1)), rule)[0].sum()
        np.testing.assert_allclose(direct + 0.5 * at @ at, loss(at, rule, *train)[0], atol=1e-8, rtol=0)
    result = minimize(
        loss,
        initial,
        args=(rule, *train),
        jac=True,
        bounds=bounds,
        method="L-BFGS-B",
        options=dict(maxiter=1500, ftol=1e-11, maxcor=25),
    )
    assert result.success, result.message
    return result.x


def references():
    x, y, g, ids = cv.b.load_manifest()
    assert "Transported" not in x and "Name" not in x
    n = len(y)
    yy, gg, previous, names, tags, _ = po.load()
    cv.equal(y, yy)
    cv.equal(g[:n], gg)
    folds = tags[:, np.unique(gg, return_inverse=True)[1]]
    cv.equal(folds[-1], tw.folds(g, n))
    digests = {}

    def source(key):
        r = rb.report(key)
        path = rb.ev.ROOT / r["cache"]
        assert cv.b.sha256(path) == r["sha256"]
        digests[key] = r["sha256"]
        return np.load(path)

    with source("route_europa") as z:
        cv.equal(z["ids"], ids)
        cv.equal(z["panels"], names)
        current = z["dev"]
    with source("fresh_assess") as z:
        cv.equal(z["ids"], ids[:n])
        cv.equal(z["fold"], fa.fresh.folds(g, n))
        folds = np.vstack([folds, z["fold"]])
        current = np.vstack([current, z["both"]])
        previous = np.vstack([previous, z["original"]])
        fresh_bill = z["route_bill"]
    assert ((current > 0) & (current < 1)).all()
    return (x, y, g, ids), (*names, "fresh"), folds, current, previous, fresh_bill, digests


def inputs():
    args, names, folds, current, previous, fresh_bill, digests = references()
    x, y, g, ids = args
    n = len(y)
    pay, zero, original = lin.design(x, g, ids)
    route = rw.variants(x, g, pay, original)[0][1]
    data, bank, rows, service = pc.inputs(x, g)
    cv.equal(bank, pay)
    rows = rows[rows < n]
    partial = pc.partial_design(x, g, data, pay, rows, service)
    active = np.flatnonzero(pay < n)
    other = np.flatnonzero(zero < n)
    paid = np.sort(np.r_[pay[active], rows])
    cv.equal(np.flatnonzero(np.isfinite(fresh_bill)), paid)
    assert len(np.unique(np.r_[paid, zero[other]])) == 5345
    design = (pay, zero, active, other, rows, partial, paid)
    return args, design, original, route, names, folds, current, previous, fresh_bill, digests


def panel(y, g, f, design, arrays, ref, check):
    pay, zero, active, other, rows, partial, paid = design
    A, B, R, S, Z, V = arrays
    X, U = np.c_[A, R], np.c_[B, S]
    cuts = np.cumsum([m.shape[1] for m in (A, R, Z)])
    bounds = [(None, None)] * (cuts[-1] + 1)
    bounds[cuts[0] - 5 : cuts[0]] = [(None, 0), (0, None), (0, None), (None, 0), (None, 0)]
    bounds[-1] = (0, None)
    raw = np.full((1 + len(RULES), len(y)), np.nan)
    for k in np.unique(f):
        t, q = active[f[pay[active]] != k], active[f[pay[active]] == k]
        v, w = other[f[zero[other]] != k], other[f[zero[other]] == k]
        ask = f[rows] == k
        assert not np.intersect1d(g[np.r_[pay[t], zero[v]]], g[: len(y)][f == k]).size
        base = lin.coefficients(t, EMPTY, arrays, y[pay[t]], EMPTY, "separate")
        low = np.concatenate(jp.independent(B[v], S[v], y[zero[v]]))
        train = X[t], 2.0 * y[pay[t]] - 1, Z[t], V[t]
        nonpayer = U[v], 2.0 * y[zero[v]] - 1
        for j, rule in enumerate(("log", *RULES)):
            if j:
                theta = refit(np.concatenate(base), rule, train, bounds, check and k == 0)
                params = np.split(theta, cuts)
                coefs = refit(low, rule, nonpayer, None, check and k == 0)
            else:
                params, coefs = base, low
            known, extra = pc.predict(params, arrays, q, partial, ask, np.full(len(rows), np.nan))
            raw[j, pay[q]], raw[j, rows[ask]] = known, extra[0]
            raw[j, zero[w]] = ndtr(U[w] @ coefs)
    target = zero[other]
    assert np.isfinite(raw[:, np.r_[paid, target]]).all()
    out = np.tile(ref, (len(NAMES), 1))
    out[:3, paid] += 0.25 * (raw[1:, paid] - raw[0, paid])
    u = logit(raw[:, target].clip(1e-7, 1 - 1e-7))
    out[:3, target] = expit(logit(ref[target]) + 0.25 * (u[1:] - u[0]))
    out[3, paid] = out[0, paid]
    out[4, target] = out[0, target]
    assert ((out > 0) & (out < 1)).all()
    return out, raw[0, paid]


def evaluate(args, folds, panels, parts, names):
    _, y, g, ids = args
    order, ok = cv.up.sleep_propensity.assess(y, g[: len(y)], parts, names)
    block, good = cv.up.sleep_propensity.assess(y, (g[: len(y)] - 1) // 128, parts, names)
    full = [(r, np.vstack([pred, r])) for r, pred in parts]
    votes = ac.unanimous(y, g, ids, folds[-2], full, (*names, "baseline"))
    first = names[0]

    def total(key, field):
        return sum(votes[key][field])

    common = total(first, "repaired") > total("baseline", "repaired") and total(first, "broken") <= total(
        "baseline", "broken"
    )
    paired = {
        key: po.paired(y, slice(None), r, pred[0]) for key, (r, pred) in zip(panels, parts, strict=True)
    }
    positive = all(s["net"] > 0 and s["log_gain"] > 0 for s in paired.values())
    return dict(
        order=order,
        block=block,
        unanimous=votes,
        primary=paired,
        positive=positive,
        common=common,
        advance=bool(ok and good and positive and common),
    )


def run():
    args, design, original, route, panels, folds, current, previous, fresh_bill, digests = inputs()
    x, y, g, ids = args
    pay, zero, active, other, rows, _, paid = design
    parts = []
    for i, (name, f, ref) in enumerate(zip(panels, folds, current, strict=True)):
        pred, bill = panel(y, g, f, design, route, ref, i == 0)
        old = rw.dt.ft.update_bill(x, y, g, f, pay, original)
        np.testing.assert_allclose(
            previous[i, paid] + 0.25 * (bill - old[paid]), ref[paid], atol=1e-12, rtol=0
        )
        if name == "fresh":
            cv.equal(bill, fresh_bill[paid])
        parts.append((ref, pred))
        print(name, po.paired(y, slice(None), ref, pred[0]), flush=True)
    result = evaluate(args, folds, panels, parts, NAMES)
    result.update(
        protocol=PROTOCOL,
        sources=digests,
        panels=panels,
        methods=NAMES,
        count=dict(paid=len(active), partial=len(rows), zero=len(other)),
        limits="Development comparisons on shared labels. Unanimous masks used only after prediction.",
    )
    (cv.REPORT / "proper_scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
