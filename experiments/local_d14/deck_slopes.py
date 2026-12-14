"""Fit separate response scales for the two price levels in the shared deck model."""

import json
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from experiments.local_d14 import deck_process as d
from experiments.local_d14.deck_process import up, REPORT

NAMES = ("shared", "planet")
ARMS = (*NAMES, "mix_shared", "mix_planet", "mix_fixed")


def objective(beta, data, ctx, t, labels, H, predict=None):
    X, Z, U, Q = data
    d0 = X.shape[1]
    end = d0 + Z.shape[1]
    score = X @ beta[:d0]
    w = expit(U + Q + Z @ beta[d0:end])
    rate = np.exp(0.5 * (H @ beta[end + 1 :]))
    high = score * rate + 3 * beta[end]
    sign = 2.0 * labels - 1.0
    a = 1 - w
    b = w.copy()
    a[t] *= expit(sign * score[t])
    b[t] *= expit(sign * high[t])
    ll, h = d.partition(ctx, a, b)
    if predict is not None:
        q = predict
        assert not np.intersect1d(t, q).size
        return expit(score[q]) * (1 - h[q]) + expit(high[q]) * h[q]
    above = h[t] * (expit(high[t]) - labels)
    common = (1 - h[t]) * (expit(score[t]) - labels) + above * rate[t]
    grad = np.r_[X[t].T @ common, Z.T @ (w - h), 3 * above.sum(), 0.5 * H[t].T @ (above * score[t] * rate[t])]
    return 0.5 * beta @ beta - ll, grad + beta


def evaluate(data, ctx, t, q, labels):
    initial = d.ps.coefficients(data, t, labels, "conditional")[0]
    fixed = d.train_track(data, ctx, t, q, labels, initial)
    preds = [fixed]
    stats = []
    for H in (np.ones((len(data[0]), 1)), data[1][:, :3]):
        m = H.shape[1]
        args = (data, ctx, t, labels, H)
        start = np.r_[initial, np.zeros(m)]
        opt = minimize(
            objective,
            start,
            args=args,
            jac=True,
            method="L-BFGS-B",
            bounds=[(None, None)] * (len(initial) - 1)
            + [(0, None)]
            + [(-2 * np.log(5.0), 2 * np.log(5.0))] * m,
            options=dict(ftol=1.0e-10, maxiter=1500, maxcor=25),
        )
        assert opt.success, opt.message
        stats.append(
            dict(scales=np.exp(0.5 * opt.x[-m:]).round(5).tolist(), gap=round(float(3 * opt.x[-m - 1]), 5))
        )
        preds.append(objective(opt.x, *args, predict=q))
    return np.stack(preds), stats


def setup(x, g):
    ref = json.loads((REPORT / "deck_fit.json").read_text())
    rows, _, arrays, _ = d.j.design(x, g)
    X, Z, U, Q = arrays
    ctx = d.context(list(d.layouts(x, g, rows)), len(rows), ref["settings"])
    data = X, np.c_[Z[:, :31], 0.5 * Z[:, :3] * Q[:, None]], U, Q
    up.equal(data[1][:, :3].sum(1), 1)
    return rows, data, ctx, ref


def run():
    x, y, g, ids, base = d.sq.age_transfer.inputs()
    n = len(y)
    rows, data, ctx, ref = setup(x, g)
    i = rows[rows < n]
    pos = np.setdiff1d(np.arange(len(i)), ctx[0])
    take = i[pos]
    assert len(take) == ref["n"]
    counts, parameters, native, parts = [], [], [], []
    for index, (key, p) in enumerate(zip(up.PANELS, base, strict=True)):
        fold = up.late_transfer.inputs(key, ids, g, n)[0][i]
        out = np.full((3, len(i)), np.nan)
        parameters.append([])
        for k in np.unique(fold):
            t, q = np.where(fold != k)[0], np.where(fold == k)[0]
            assert not np.intersect1d(g[i[t]], g[i[q]]).size
            out[:, q], stats = evaluate(data, ctx, t, q, y[i[t]])
            parameters[-1].append(stats)
        a, b, c = out[:, pos]
        assert np.isfinite(out).all()
        counts.append(((out[:, pos] >= 0.5) == y[take]).sum(1).tolist())
        assert counts[-1][0] == ref["correct"][index][2]
        native.append((a, np.stack((b, c))))
        proposed = np.tile(p, (len(ARMS), 1))
        logodds = logit(out[:, pos].clip(1.0e-9, 1.0 - 1.0e-9))
        proposed[:2, take] = expit(logit(p[take]) + 0.5 * (logodds[1:] - logodds[0]))
        proposed[2:, take] = 0.75 * p[take] + 0.25 * np.stack((b, c, a))
        parts.append((p, proposed))
        print(key, counts[-1], flush=True)
    score = up.sleep_propensity.assess
    basic, _ = score(y[take], g[take], native, NAMES)
    full, ok = score(y, g, parts, ARMS)
    assert full["mix_fixed"] == ref["full"]["joint"]
    report = dict(
        protocol="65d729ab",
        panels=up.PANELS,
        n=len(take),
        order=["mean", "lower", "upper"],
        arms=ARMS,
        correct_fixed_shared_planet=counts,
        parameters=parameters,
        native=basic,
        full=full,
        advance=bool(ok and all(basic["shared"][v][0] > 0 for v in ("net", "log_gain"))),
        limits="Chosen after reviewing development residuals of the fixed model. Partitions share outcomes.",
    )
    (REPORT / "deck_slopes.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
