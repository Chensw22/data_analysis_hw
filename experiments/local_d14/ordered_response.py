"""Fit shared spending slopes with two ordered response levels and a price-dependent mixing weight."""

import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from threadpoolctl import threadpool_limits

from experiments.local_d14 import (
    bill_response,
    booking3,
    calibration_average,
    joint_prices as prices,
    late_transfer,
)
from experiments.local_d14.roster_contrasts import REPORT

ARMS = ("mixture", "single", "no_price", "counts")


def design(x, g):
    table = prices.port_lattice.counts()
    orders, code = np.unique(g, return_inverse=True)
    part = (np.random.default_rng(prices.SEED).permutation(len(orders)) % 4)[code]
    _, existing = bill_response.design(x, g)
    previous = json.loads((REPORT / "joint_prices.json").read_text())["auxiliary"]
    data = {}
    for home in prices.SETTINGS:
        i, raw = prices.make(x, table, home)
        ok, base, basket, ratios = existing[home]
        np.testing.assert_array_equal(i, np.flatnonzero(ok))
        z = np.full((len(i), raw[4] + 1), np.nan)
        for k in range(4):
            train = part[i] != k
            assert not np.intersect1d(g[i[train]], g[i[~train]]).size
            z[~train], logp = prices.fit(raw, train, True, posterior=True)
            np.testing.assert_allclose(
                logp.sum(), previous[home]["main"]["by_fold"][k][1], atol=1.0e-5, rtol=0
            )
        np.testing.assert_allclose(z.sum(1), 1, atol=1.0e-12, rtol=0)
        assert np.all(z >= 0)
        data[home] = (i, basket, base, z, ratios)
    return data


def loss(theta, X, Z, y):
    n = X.shape[1]
    a = X @ theta[:n]
    sign = 2.0 * y - 1
    if Z is None:
        ll = log_expit(sign * a)
        gradient = X.T @ (sign * expit(-sign * a))
    else:
        gate = Z @ theta[n:-1]
        lo = a - theta[-1]
        hi = a + theta[-1]
        neg = log_expit(-gate) + log_expit(sign * lo)
        pos = log_expit(gate) + log_expit(sign * hi)
        ll = np.logaddexp(neg, pos)
        w = np.exp(pos - ll)
        up = w * sign * expit(-sign * hi)
        down = (1 - w) * sign * expit(-sign * lo)
        gradient = np.r_[X.T @ (up + down), Z.T @ (w - expit(gate)), (up - down).sum()]
    return 0.5 * theta @ theta - ll.sum(), theta - gradient


def forecast(X, Z, t, q, y):
    n = X.shape[1]

    def optimize(start, bounds=None):
        opt = minimize(
            loss,
            start,
            args=(X[t], None if Z is None else Z[t], y),
            method="L-BFGS-B",
            bounds=bounds,
            jac=True,
            options=dict(maxiter=1000, ftol=1.0e-11, maxcor=25),
        )
        assert opt.success, opt.message
        return opt

    if Z is None:
        model = optimize(np.zeros(n))
        return expit(X[q] @ model.x), None
    b = [(None, None)] * (n + Z.shape[1]) + [(0, None)]
    fits = [optimize(np.r_[np.zeros(len(b) - 1), d], b) for d in (1.0, 3.0)]
    beta = min(fits, key=lambda m: m.fun).x
    p = expit(Z[q] @ beta[n:-1])
    a = X[q] @ beta[:n]
    return p * expit(a + beta[-1]) + (1 - p) * expit(a - beta[-1]), float(beta[-1])


def panel(key, data, y, g, ids):
    fold, p, _ = late_transfer.inputs(key, ids, g, len(y))
    estimates = np.tile(p, (len(ARMS), 1))
    widths = {}
    for home, (i, basket, base, z, counts) in data.items():
        use = i[i < len(y)]
        widths[home] = []
        for k in np.unique(fold):
            t = np.flatnonzero(fold[use] != k)
            q = np.flatnonzero(fold[use] == k)
            assert not np.intersect1d(g[use[t]], g[use[q]]).size
            fits = [
                (basket, np.c_[base, z]),
                (np.c_[basket, base[:, -2:], z], None),
                (basket, base),
                (basket, np.c_[base, counts]),
            ]
            widths[home].append([])
            for j, (X, Z) in enumerate(fits):
                estimates[j, use[q]], d = forecast(X, Z, t, q, y[use[t]])
                if d is not None:
                    widths[home][-1].append(round(d, 4))
    assert np.all(np.isfinite(estimates))
    print(key, (np.sum((estimates >= 0.5) == y, 1) - np.sum((p >= 0.5) == y)).tolist(), flush=True)
    return p, estimates, widths


def run():
    x, y, g, ids = booking3.load_manifest()
    data = design(x, g)
    panels = {k: panel(k, data, y, g, ids) for k in late_transfer.PANELS}
    p = np.stack([a[0] for a in panels.values()])
    pred = np.stack([a[1] for a in panels.values()], axis=1)

    def compare(parent, variants):
        out = {}
        stats = calibration_average.uncertainty(g[: len(y)], y, parent, variants.values())
        for (key, v), (net, ll) in zip(variants.items(), stats, strict=True):
            good = (v >= 0.5) == y
            old = (parent >= 0.5) == y
            out[key] = dict(
                net=net.tolist(),
                log_gain=ll.tolist(),
                fixed=(good & ~old).sum(1).tolist(),
                harmed=(~good & old).sum(1).tolist(),
                correct=good.sum(1).tolist(),
            )
            print(key, net, ll, flush=True)
        return out

    direct = dict(zip(ARMS, pred, strict=True))
    blended = {k: 0.5 * (p + v) for k, v in direct.items()}
    vs_parent = compare(p, direct | {k + "_half": v for k, v in blended.items()})
    controls = {k: compare(v, {"mixture": pred[0]})["mixture"] for k, v in list(direct.items())[1:]}
    advance = all(
        vs_parent["mixture_half"][m][1] > 0 and controls["single"][m][0] > 0 for m in ("net", "log_gain")
    )
    report = dict(
        protocol="a21eb2fa",
        panels=list(panels),
        summary_order=["mean", "lower", "upper"],
        d_order=["mixture", "no_price", "counts"],
        widths={k: a[2] for k, a in panels.items()},
        vs_food_density=vs_parent,
        mixture_vs_controls=controls,
        advance=advance,
        limits="Same training outcomes used repeatedly for development. Price frequencies and unlabeled roster fields enter the auxiliary model, with complete orders held out.",
    )
    (REPORT / "ordered_response.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
