"""Pooled expense response fitting the two fare states together with transported labels."""

import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, log_expit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import peer_prices, europa_position
from experiments.local_d14.paired_tariffs import REPORT, ap, booking3, late_transfer, pa, sleep_propensity

NAMES = ("joint", "conditional", "fixed", "single", "anchors")


def design(x, g):
    assert "Transported" not in x
    z = peer_prices.features(x, g)[0][0]
    rows = np.flatnonzero(np.isfinite(z) & x.HomePlanet.notna().to_numpy())
    home = x.HomePlanet.iloc[rows].map(dict(zip(ap.HOME, range(3), strict=True))).to_numpy(int)
    ones = np.eye(3)[home]
    _, _, reg, pos, fee = europa_position.design(x, g)
    price = fee[rows] / 1000
    total = price[:, :2].sum(1)
    share = price[:, :2] / total[:, None]

    def by_home(mat):
        return (ones[:, :, None] * mat[:, None, :]).reshape(len(rows), -1)

    # Shared slopes are regularized on the same currency scale in all three populations.
    spend = np.c_[2 * price[:, :2], 0.75 * price[:, 2:], np.log1p(10 * price[:, :2]), share]
    common = reg[rows]
    X = np.c_[common, 0.55 * pos[rows], ones, spend, 0.5 * by_home(common), 0.25 * by_home(spend)]
    X = X[:, np.any(X != 0, axis=0)]
    age = x.Age.to_numpy()[rows]
    vip = x.VIP.eq("True").fillna(False).to_numpy(float)[rows]
    route = x.Destination.to_numpy()[rows]
    reg0 = np.c_[
        0.35 * (age < 18),
        0.35 * (age < 25),
        0.2 * (age - 30) / 15,
        0.3 * vip,
        0.3 * (route == "55 Cancri e"),
        0.3 * (route == "PSO J318.5-22"),
        0.3 * np.log(np.bincount(g)[g[rows]]),
    ]
    Z = np.c_[ones, reg0, by_home(reg0)]
    prior = logit(np.array([0.10, 0.05, 0.20]))[home]
    assert np.isfinite(X).all() and np.isfinite(Z).all()
    return rows, (X, Z, prior, z[rows])


def objective(beta, X, Z, prior, ratio, y, mode):
    width = X.shape[1]
    score = X @ beta[:width]
    sign = 2.0 * y - 1
    if mode == "single":
        ll = log_expit(sign * score)
        grad = X.T @ (expit(score) - y)
    else:
        gate = prior + Z @ beta[width:-1]
        gap = 3 * beta[-1]
        a = log_expit(sign * score)
        b = log_expit(sign * (score + gap)) + gate + ratio
        numer = np.logaddexp(a, b)
        norm = gate + ratio if mode == "conditional" else gate
        ll = numer - np.logaddexp(0, norm)
        posterior = expit(b - a)
        up = posterior * (expit(score + gap) - y)
        down = (1 - posterior) * (expit(score) - y)
        grad = np.r_[X.T @ (up + down), Z.T @ (expit(norm) - posterior), 3 * up.sum()]
    return 0.5 * beta @ beta - ll.sum(), grad + beta


def fit(arrays, t, q, y, mode):
    X, Z, prior, ratio = arrays
    if mode == "fixed":
        Z = Z[:, :0]
    if mode == "single":
        X = np.c_[X, ratio]
        start = np.zeros(X.shape[1])
        bounds = None
    else:
        start = np.r_[np.zeros(X.shape[1] + Z.shape[1]), 1.0]
        bounds = [(None, None)] * (len(start) - 1) + [(0, None)]
    opt = minimize(
        objective,
        start,
        args=(X[t], Z[t], prior[t], ratio[t], y, mode),
        jac=True,
        bounds=bounds,
        method="L-BFGS-B",
        options=dict(maxiter=1200, maxcor=25, ftol=1e-11),
    )
    assert opt.success, opt.message
    b = opt.x
    s = X[q] @ b[: X.shape[1]]
    if mode == "single":
        return expit(s), None
    m = expit(prior[q] + ratio[q] + Z[q] @ b[X.shape[1] : -1])
    return (1 - m) * expit(s) + m * expit(s + 3 * b[-1]), round(float(3 * b[-1]), 4)


def panel(key, y, g, ids, fields, i, arrays):
    fold, p, _ = late_transfer.inputs(key, ids, g, len(y))
    out = np.full((len(NAMES), len(y)), np.nan)
    gaps = []
    for k in np.unique(fold):
        t = np.where(fold[i] != k)[0]
        q = np.where(fold[i] == k)[0]
        assert not np.intersect1d(g[i[t]], g[i[q]]).size
        gaps.append([])
        for j, mode in enumerate(NAMES[:-1]):
            out[j, i[q]], value = fit(arrays, t, q, y[i[t]], mode)
            if value is not None:
                gaps[-1].append(value)
        for field in fields.values():
            u = field[0][field[0] < len(y)]
            a, b = np.where(fold[u] != k)[0], np.where(fold[u] == k)[0]
            assert not np.intersect1d(g[u[a]], g[u[b]]).size
            scores, _ = pa.forecast(field, a, b, y[u[a]])
            out[-1, u[b]] = expit(scores[1])
    assert np.array_equal(np.flatnonzero(np.isfinite(out).all(0)), i)
    pred = out[:, i]
    assert np.all((pred > 0) & (pred < 1))
    correct = ((pred >= 0.5) == y[i]).sum(1).tolist()
    print(key, correct, "vs", int(((p[i] >= 0.5) == y[i]).sum()), gaps, flush=True)
    return pred, p[i], correct, gaps


def run():
    x, y, g, ids = booking3.load_manifest()
    rows, arrays = design(x, g)
    i = rows[rows < len(y)]
    assert len(i) == 4232
    fields = dict(pa.inputs(x, g))
    pred, base, correct, gaps = zip(
        *(panel(k, y, g, ids, fields, i, arrays) for k in late_transfer.PANELS), strict=True
    )

    def score(parts, arms):
        return sleep_propensity.assess(y[i], g[i], parts, arms)

    native, _ = score([(v[-1], v[:-1]) for v in pred], NAMES[:-1])
    changes, _ = score([(v[1], v[[0]]) for v in pred], ("joint",))
    full, ok = score(
        [(p, np.stack([0.5 * (p + v[0]), *v])) for v, p in zip(pred, base, strict=True)], ("half", *NAMES)
    )
    for report in (native, changes):
        ok = ok and all(report["joint"][metric][0] > 0 for metric in ("net", "log_gain"))
    d = dict(
        protocol="83c4fd0c",
        arms=NAMES,
        panels=late_transfer.PANELS,
        order=["mean", "lower", "upper"],
        n=len(i),
        correct=correct,
        gaps_joint_conditional_fixed=gaps,
        vs_anchor=native,
        vs_conditional=changes,
        vs_food=full,
        advance=bool(ok),
        limits="Different partitions reuse training outcomes. Joint likelihood is a working model using estimated density ratios.",
    )
    (REPORT / "pooled_states.json").write_text(json.dumps(d, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
