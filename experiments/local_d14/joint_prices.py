"""Model fare-specific associations with registration and multiplier using unlabeled bookings."""

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.local_d14 import (
    booking3,
    booking3_eval,
    fare_posterior,
    late_transfer,
    missing_share,
    port_lattice,
)
from experiments.local_d14.roster_contrasts import FEES, REPORT, odds

SEED = 20270126
ARMS = ("main", "joint", "independent", "old_rounding", "displaced")
SETTINGS = {"Earth": (3, 0.0221, 0.11495, range(-2, 3)), "Mars": (2, 0.0078, -0.0939, (0, 1))}


def amounts(a, alpha, corrected):
    if corrected:
        m = np.where(a > 0, 0.5 + (alpha - 1) / (12 * (a + 0.5)), alpha / (1 + alpha))
        v = np.where(a > 0, 1 / 12, alpha / ((alpha + 2) * (1 + alpha) ** 2))
    else:
        m = 0.5 * (a > 0)
        v = (a > 0) / 12
    return (a + m).sum(1), np.sqrt(v.sum(1) + 0.04)


def make(x, tab, home, corrected=True, displace=0.0):
    assert "Transported" not in x
    a = x[FEES].to_numpy(float)
    i = np.flatnonzero((a.sum(1) > 0) & x.HomePlanet.eq(home).fillna(False).to_numpy(bool))
    rows = x.iloc[i]
    c, d, s, levels = SETTINGS[home]
    b, sigma = amounts(a[i], missing_share.ALPHA[3 - c], corrected)
    sub = tab[tab.pclass == c]
    hist = sub.pivot(index="fare", columns="embarked", values="count").reindex(columns=list("SQC")).fillna(0)
    fare = 100 * hist.index.to_numpy() + displace
    h = hist.to_numpy()
    pool = h.sum(1) / h.sum()
    rates = np.c_[0.9 * h / h.sum(0) + 0.1 * pool[:, None], pool].T
    route = pd.Categorical(rows.Destination, categories=port_lattice.ROUTES).codes % 4
    age = np.where(rows.Age.isna(), 3, np.digitize(rows.Age, [18, 25]))
    deck = rows.Deck.fillna("?").factorize(sort=True)[0]
    context, code = np.unique(np.c_[deck, age, route], axis=0, return_inverse=True)
    j, ag, rt = context.T
    extra = np.c_[np.eye(j.max() + 1)[j], np.eye(4)[ag]]
    fixed = np.c_[np.full(len(j), 4.0), extra, np.eye(4)[rt]]
    weights = rates[rt]
    multiplier = np.exp([m * d + level * s for m in (-1, 0, 1) for level in levels])
    price = (multiplier[:, None] * fare).ravel()
    # The same diffuse log-normal mixture covers unrecognized fares in both models.
    gap = np.log(b[:, None] / fare) / 0.35
    broad = (np.exp(-(gap**2) / 2) * rates[route]).sum(1) / (0.35 * b * np.sqrt(2 * np.pi))
    order = np.argsort(price)
    lo = np.searchsorted(price[order], b - 10 * sigma)
    hi = np.searchsorted(price[order], b + 10 * sigma, side="right")
    ix = np.repeat(np.arange(len(b)), hi - lo)
    jx = order[np.arange(len(ix)) + np.repeat(hi - np.cumsum(hi - lo), hi - lo)]
    dist = (b[ix] - price[jx]) / sigma[ix]
    val = np.exp(-(dist**2) / 2) / (np.sqrt(2 * np.pi) * sigma[ix])
    return i, (fixed, extra, weights, code, len(multiplier), ix, jx, val, broad)


def objective(data, train, joint):
    X, A, W, c, m, r, j, k, b = data
    n, f = W.shape
    width = m * f
    split = X.shape[1] * m
    count = np.bincount(c[train], minlength=n)
    use = train[r]
    h = r[use]
    z = j[use] + width * c[h]
    kernel = k[use]
    params = split + (A.shape[1] + m) * f * int(joint)
    penalty = np.full(params, 3.0)
    penalty[split:] = 4.0

    def fields(theta):
        eta = (X @ theta[:split].reshape(-1, m))[:, :, None]
        if joint:
            values = theta[split:].reshape(-1, f)
            eta = eta + (A @ values[m:])[:, None, :] + values[None, :m, :]
        return (np.exp(eta) * W[:, None, :]).reshape(n, width)

    # The diffuse component has log weight 0, fixing the common intercept.
    def fun(theta):
        mass = fields(theta)
        norm = 1 + mass.sum(1)
        unnorm = mass.ravel()[z] * kernel
        obs = np.bincount(h, weights=unnorm, minlength=len(b)) + b
        loss = count @ np.log(norm) - np.log(obs[train]).sum() + 0.5 * (theta * penalty) @ theta
        resp = np.bincount(z, weights=unnorm / obs[h], minlength=mass.size).reshape(mass.shape)
        grad = (mass * (count / norm)[:, None] - resp).reshape(n, m, f)
        result = (X.T @ grad.sum(2)).ravel()
        if joint:
            result = np.r_[result, grad.sum(0).ravel(), (A.T @ grad.sum(1)).ravel()]
        return loss, result + theta * penalty

    return fun, fields, np.zeros(params)


def fit(data, t, joint, *, posterior=False):
    X, A, W, c, m, r, j, k, b = data
    cost, fields, theta = objective(data, t, joint)
    opt = minimize(
        cost, theta, jac=True, method="L-BFGS-B", options=dict(maxiter=2400, ftol=1e-11, maxcor=25)
    )
    assert opt.success, opt.message
    mass = fields(opt.x)
    prior = mass.reshape(len(X), m, -1).sum(2)[c]
    u = mass[c[r], j] * k
    sharp = np.bincount(m * r + j // W.shape[1], weights=u, minlength=m * len(c)).reshape(-1, m)
    prior = np.c_[prior, np.ones(len(c))]
    post = np.c_[sharp, b]
    ll = np.log(post.sum(1) / prior.sum(1))
    fractions = post / post.sum(1)[:, None]
    if posterior:
        return fractions[~t], ll[~t]
    effect = fractions - prior / prior.sum(1)[:, None]
    assert abs(effect.sum(1)).max() < 1e-10
    return effect[~t], ll[~t]


def crossfit(x, g):
    table = port_lattice.counts()
    orders, code = np.unique(g, return_inverse=True)
    fold = (np.random.default_rng(SEED).permutation(len(orders)) % 4)[code]
    cols = []
    report = {}
    for home in SETTINGS:
        scores = report[home] = {}
        for key, opts in [
            ("main", {}),
            ("old_rounding", dict(corrected=False)),
            ("displaced", dict(displace=16.0)),
        ]:
            i, data = make(x, table, home, **opts)
            store = np.zeros((2, len(g), data[4] + 1))
            ll = []
            for h in range(4):
                t = fold[i] != h
                assert not np.intersect1d(g[i[t]], g[i[~t]]).size
                values = []
                for z in (0, 1):
                    store[z, i[~t]], density = fit(data, t, bool(z))
                    values.append(float(density.sum()))
                ll.append(values)
            delta = store[1] - store[0]
            if key == "main":
                out = [delta, store[1], store[0]]
            else:
                out.append(delta)
            scores[key] = dict(
                by_fold=np.round(ll, 5).tolist(), gain=round(float(np.diff(ll, axis=1).sum()), 4)
            )
            print(home, key, scores[key]["gain"], flush=True)
        cols.append(np.stack(out))
    return np.concatenate(cols, axis=2), report


def panel(key, features, y, g, ids, Z):
    fold, p, _ = late_transfer.inputs(key, ids, g, len(y))
    scores = np.full((len(Z), len(y)), np.nan)
    for h in np.unique(fold):
        t, q = np.flatnonzero(fold != h), np.flatnonzero(fold == h)
        assert not np.intersect1d(g[t], g[q]).size
        p0 = booking3_eval.inner_teacher(features[t], g[t], y[t], np.arange(len(t)))
        for j, z in enumerate(Z):
            d = fare_posterior.estimate(z, t, y[t], p0, q)
            scores[j, q] = np.where(d == 0, p[q], expit(odds(p[q]) + d))
    assert np.isfinite(scores).all()
    rows = {}
    for name, v in zip(ARMS, scores, strict=True):
        rec = booking3_eval.summary(y, g, fold, p, v)
        rows[name] = {k: rec[k] for k in ("correct", "fixed", "harmed", "net", "log_gain", "by_fold")} | dict(
            interval=rec["orders"]["interval"]
        )
    print(key, [(r["net"], r["log_gain"]) for r in rows.values()], flush=True)
    return rows


def run():
    x, y, g, ids = booking3.load_manifest()
    Z, aux = crossfit(x, g)
    design = np.c_[
        booking3_eval.inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)
    ]
    results = {k: panel(k, design, y, g, ids, Z) for k in late_transfer.PANELS}
    advance = all(results[k]["main"][a] > 0 for k in ("new", "aligned", "block") for a in ("net", "log_gain"))
    result = dict(
        protocol="1621961c",
        seed=SEED,
        advance=advance,
        likelihood_order=["independent", "joint"],
        auxiliary=aux,
        panels=results,
        limits="Unlabeled price fits use visible orders and historical public tariff counts. Development splits reuse outcomes. No test targets are available.",
    )
    (REPORT / "joint_prices.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
