"""Compare asymmetric and logistic links on the same held Earth nonpayer orders."""

import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import proper_scores as ps, profile_odds as po

cv = ps.cv
PROTOCOL = "55d67245"
NAMES = ("cloglog", "logistic", "reversed", "difference")
L = np.log(2.0)
S = 0.5 / L


def hazard(z):
    return L * np.exp(S * z)


def objective(beta, X, y):
    h = hazard(X @ beta)
    on = y == 1
    p = -np.expm1(-h[on])
    loss = h[~on].sum() - np.log(p).sum()
    grad = S * h
    grad[on] *= -np.exp(-h[on]) / p
    return loss + 0.5 * beta @ beta, X.T @ grad + beta


def fit(X, y, held):
    result = minimize(
        objective,
        np.zeros(X.shape[1]),
        args=(X, y),
        method="L-BFGS-B",
        jac=True,
        options=dict(ftol=1e-14, gtol=1e-9, maxiter=400, maxls=50),
    )
    assert result.success, result.message
    # Refine the last step for nearly collinear registration indicators.
    h = hazard(X @ result.x)
    curvature = S * S * h
    on = y == 1
    p = -np.expm1(-h[on])
    curvature[on] *= np.exp(-h[on]) * (h[on] / p - 1) / p
    info = X.T @ (curvature[:, None] * X) + np.eye(X.shape[1])
    beta = result.x - np.linalg.solve(info, result.jac)
    assert abs(objective(beta, X, y)[1]).max() < 1e-5
    return -np.expm1(-hazard(held @ beta))


def check(X, y):
    rng = np.random.default_rng(20270314)
    b = rng.normal(0, 0.15, X.shape[1])

    def direct(beta):
        p = -np.expm1(-hazard(X @ beta))
        return -np.log(np.where(y, p, 1 - p)).sum() + 0.5 * beta @ beta

    value, grad = objective(b, X, y)
    np.testing.assert_allclose(value, direct(b), atol=1e-9, rtol=0)
    num = [(direct(b + d) - direct(b - d)) / 2e-5 for d in 1e-5 * np.eye(len(b))]
    np.testing.assert_allclose(grad, num, atol=1e-6, rtol=0)
    np.testing.assert_allclose([-np.expm1(-L), L * S * np.exp(-L)], [0.5, 0.25], atol=1e-15)


def panel(X, y, g, i, f, ref):
    raw = np.full((3, len(i)), np.nan)
    for k in np.unique(f):
        t = i[f[i] != k]
        q = np.flatnonzero(f[i] == k)
        assert not np.intersect1d(g[t], g[: len(y)][f == k]).size
        train, held = X[t], X[i[q]]
        raw[0, q] = fit(train, y[t], held)
        raw[1, q] = expit(held @ po.estimate(train, y[t]))
        raw[2, q] = 1 - fit(train, 1 - y[t], held)
    assert ((raw >= 0) & (raw <= 1)).all()
    raw = raw.clip(1e-12, 1 - 1e-12)
    out = np.tile(ref, (len(NAMES), 1))
    out[:3, i] = 0.75 * ref[i] + 0.25 * raw
    out[3, i] = expit(logit(ref[i]) + 0.25 * (logit(raw[0]) - logit(raw[1])))
    return raw, out


def run():
    args, panels, folds, current, _, _, sources = ps.references()
    x, y, g, ids = args
    cell, _, start, loc, full = po.design(x, g, ids)
    X = np.c_[start, full]
    i = np.flatnonzero(cell[: len(y)] == 4)
    peak = i[loc[i, 0] / 2 >= 0.8]
    cv.equal([len(i), len(peak), y[peak].sum()], [1777, 137, 137])
    check(X[i], y[i])
    parts = []
    native = []
    detail = {}
    for name, f, ref in zip(panels, folds, current, strict=True):
        raw, out = panel(X, y, g, i, f, ref)
        parts.append((ref, out))
        native.append((raw[1], raw[[0, 2]]))
        detail[name] = dict(
            peak=ps.po.paired(y, peak, ref, out[0]),
            standalone_correct=((raw >= 0.5) == y[i]).sum(1).tolist(),
            standalone_ll=np.log(np.where(y[i], raw, 1 - raw)).sum(1).round(5).tolist(),
        )
        print(name, ps.po.paired(y, i, ref, out[0]), flush=True)
    result = ps.evaluate(args, folds, panels, parts, NAMES)
    baseline = ps.rb.report("profile_odds")["stats"]
    for method in ("joint", "joint_only"):
        net = []
        for j in (-3, -2):
            ref, out = parts[j]
            pred = out[1, i] if method == "joint" else native[j][0]
            net.append(int(((pred >= 0.5) == y[i]).sum() - ((ref[i] >= 0.5) == y[i]).sum()))
        cv.equal(net, baseline[method]["net_by_split"])
    standalone, _ = cv.up.sleep_propensity.assess(y[i], g[i], native, ("cloglog", "reversed"))
    a, b = (result["order"][k] for k in NAMES[:2])
    ahead = all(a[key][0] > b[key][0] for key in ("net", "log_gain"))
    result.update(
        protocol=PROTOCOL,
        panels=panels,
        sources=sources,
        methods=NAMES,
        ahead=ahead,
        advance=bool(result["advance"] and ahead),
        standalone=standalone,
        details=detail,
        limits="The peak was inspected in development. Repeated splits share outcomes.",
    )
    (cv.REPORT / "nonpayer_links.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
