"""Estimate a shared distribution of aligned reference prices, using no target labels."""

import json

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from experiments.local_d14 import (
    aligned_prices as ap,
    booking3,
    late_transfer,
    port_lattice,
    price_anchors as pa,
    sleep_propensity,
)
from experiments.local_d14.roster_contrasts import REPORT

SEED = 20270129
MODEL = ("paired", "displaced", "no_port")
ARMS = ("half", "full", "replace", "displaced", "no_port")


def catalog(h, tab, mode):
    t = tab[tab.pclass == 3 - h]
    fares = 100 * t.fare.to_numpy() + 16 * (mode == "displaced")
    route = t.embarked.fillna("S").map(dict(zip("CQS", ap.ROUTE[h], strict=True))).to_numpy(float)
    ok = np.isfinite(route)
    original = 1000 * np.log(fares[ok])
    if mode != "no_port":
        original -= route[ok]
    centers = original[:, None, None] - ap.AGE[h, None, :, None] - np.array([0.0, ap.PEAK[h]])
    mass = t["count"].to_numpy(float)[ok]
    mass = np.broadcast_to(mass[:, None, None], centers.shape)
    support, index = np.unique(centers.ravel(), return_inverse=True)
    freq = np.bincount(index, weights=mass.ravel())
    return support, np.r_[0.9 * freq / freq.sum(), 0.1]


def densities(z, s, peak, support, prior):
    mu = np.average(support, weights=prior[:-1])
    broad = np.exp(-0.5 * ((z - mu) / 700) ** 2) / 700

    def kernel(query):
        lo = np.searchsorted(support, query - 8 * s)
        hi = np.searchsorted(support, query + 8 * s, "right")
        n = hi - lo
        i = np.repeat(np.arange(len(z)), n)
        j = np.arange(n.sum()) + np.repeat(hi - n.cumsum(), n)
        k = np.exp(-0.5 * ((query[i] - support[j]) / s[i]) ** 2) / s[i]
        sharp = csr_matrix((k, (i, j)), shape=(len(z), len(support)))
        return hstack((sharp, broad[:, None]), format="csr") / np.sqrt(2 * np.pi)

    return kernel(z), kernel(z - peak)


def fit(K, prior, t):
    a, b = (x[t] for x in K)
    theta = prior.copy()
    mix = 0.2
    for _ in range(80):
        base = a @ theta
        shifted = b @ theta
        inv = 1 / ((1 - mix) * base + mix * shifted)
        new = theta * ((1 - mix) * (a.T @ inv) + mix * (b.T @ inv))
        mix = (2 + mix * (shifted @ inv)) / (10 + len(t))
        theta = (new + 100 * prior) / (100 + len(t))
    np.testing.assert_allclose(theta.sum(), 1, atol=1e-11, rtol=0)
    assert 0 < mix < 1
    return theta, mix


def features(x, g):
    tab = port_lattice.counts()
    orders, code = np.unique(g, return_inverse=True)
    fold = (np.random.default_rng(SEED).permutation(len(orders)) % 4)[code]
    all_features = np.full((len(MODEL), len(g)), np.nan)
    diagnostics = {}
    for h, i, L, w, a, r, _ in ap.inputs(x, g):
        z = L - ap.AGE[h, a] - ap.ROUTE[h, r]
        summary = {}
        for j, mode in enumerate(MODEL):
            support, prior = catalog(h, tab, mode)
            K = densities(z, np.hypot(w, 0.15), ap.PEAK[h], support, prior)
            folds = []
            for k in range(4):
                t = np.flatnonzero(fold[i] != k)
                q = np.flatnonzero(fold[i] == k)
                assert not np.intersect1d(g[i[t]], g[i[q]]).size
                theta, mix = fit(K, prior, t)
                low, high = (m[q] @ theta for m in K)
                ll = np.log(low * (1 - mix) + high * mix)
                all_features[j, i[q]] = np.log(high / low)
                folds.append(
                    [len(q), round(float(ll.sum()), 4), round(float(mix), 4), round(float(theta[-1]), 4)]
                )
            summary[mode] = dict(total=round(sum(v[1] for v in folds), 4), by_fold=folds)
        diagnostics[ap.HOME[h]] = summary
        print(ap.HOME[h], [v["total"] for v in summary.values()], flush=True)
    return all_features, diagnostics


def predict(data, t, q, labels, catalogue):
    i, base, basket, service, aligned, raw = data
    bank = pa.evidence(aligned, raw, t, labels, service)[0]
    main, off, pooled = catalogue[:, i]
    pred = []
    for factors in [(bank,), (bank, main), (main,), (bank, off), (bank, pooled)]:
        u = np.column_stack((base, *factors))
        assert np.isfinite(u).all()
        opt = minimize(
            pa.response.loss,
            np.zeros(u.shape[1] + basket.shape[1]),
            args=(u[t], basket[t], labels.astype(float), True),
            method="L-BFGS-B",
            jac=True,
            options=dict(ftol=1.0e-11, maxiter=1200),
        )
        assert opt.success, opt.message
        pred.append(pa.response.logits(opt.x, u[q], basket[q], True)[0])
    return np.stack(pred)


def panel(key, y, g, ids, fields, catalogue):
    fold, p, _ = late_transfer.inputs(key, ids, g, len(y))
    scores = np.full((5, len(y)), np.nan)
    for data in fields.values():
        i = data[0]
        u = i[i < len(y)]
        for k in np.unique(fold):
            t = np.flatnonzero(fold[u] != k)
            q = np.flatnonzero(fold[u] == k)
            assert not np.intersect1d(g[u[t]], g[u[q]]).size
            scores[:, u[q]] = predict(data, t, q, y[u[t]], catalogue)
    keep = np.isfinite(scores[0])
    assert keep.sum() == 4232
    base = scores[0, keep]
    other = scores[1:, keep]
    delta = 0.5 * (other - base)
    change = np.vstack((delta[0], 2 * delta[0], delta[1:]))
    transfer = np.tile(p, (len(ARMS), 1))
    transfer[:, keep] = expit(logit(p[keep]) + change)
    print(key, (((transfer >= 0.5) == y).sum(1) - ((p >= 0.5) == y).sum()).tolist(), flush=True)
    return keep, (expit(base), expit(other)), (p, transfer)


def run():
    x, y, g, ids = booking3.load_manifest()
    catalogue, diag = features(x, g)
    fields = dict(pa.inputs(x, g))
    values = [panel(k, y, g, ids, fields, catalogue) for k in late_transfer.PANELS]
    i = values[0][0]
    for mask, _, _ in values:
        np.testing.assert_array_equal(mask, i)
    native, _ = sleep_propensity.assess(
        y[i], g[: len(y)][i], [p[1] for p in values], ("paired", "replace", "displaced", "no_port")
    )
    transfer, ok = sleep_propensity.assess(y, g, [p[2] for p in values], ARMS)
    result = dict(
        protocol="41d0da98",
        panels=late_transfer.PANELS,
        order=["mean", "lower", "upper"],
        folds=["n", "log_density", "shift_prior", "broad_share"],
        diagnostic=diag,
        native=native,
        transfer=transfer,
        advance=ok,
        limits="Cached public fare/port frequencies only. No individual historical labels. Age and route offsets were chosen in development. The six splits reuse outcomes.",
    )
    (REPORT / "paired_tariffs.json").write_text(json.dumps(result, indent=2) + "\n")


def contrasts(x, g, table):
    orders, code = np.unique(g, return_inverse=True)
    fold = (np.random.default_rng(SEED).permutation(len(orders)) % 4)[code]
    out = np.full(len(g), np.nan)
    for h, i, L, w, a, r, _ in ap.inputs(x, g):
        support, prior = catalog(h, table, "paired")
        z = L - ap.AGE[h, a] - ap.ROUTE[h, r]
        K = densities(z, np.hypot(w, 0.15), ap.PEAK[h], support, prior)
        for k in range(4):
            train = np.flatnonzero(fold[i] != k)
            hold = np.flatnonzero(fold[i] == k)
            theta, _ = fit(K, prior, train)
            out[i[hold]] = np.log(K[1][hold] @ theta) - np.log(K[0][hold] @ theta)
    return out


def direct():
    x, y, g, ids = booking3.load_manifest()
    n = len(y)
    vals, diag = features(x, g)
    report = json.loads((REPORT / "paired_tariffs.json").read_text())
    assert report["diagnostic"] == diag
    use = np.isfinite(vals[0]) & x.HomePlanet.notna().to_numpy()
    assert use[:n].sum() == 4232
    table = port_lattice.counts()
    np.testing.assert_allclose(contrasts(x, g, table), vals[0], atol=1e-11, rtol=0)
    base = np.stack([late_transfer.inputs(key, ids, g, n)[1] for key in late_transfer.PANELS])
    index = np.flatnonzero(use[:n])

    def shifted(change):
        ans = base.copy()
        ans[:, index] = expit(logit(base[:, index]) + change[index])
        return ans

    names = ("quarter", "eighth", "half", "unit", "displaced", "no_port")
    increments = [v * vals[0] for v in (0.25, 0.125, 0.5, 1)] + [0.25 * vals[1], 0.25 * vals[2]]
    arms = np.stack([shifted(delta) for delta in increments])
    parts = [(ref, arm) for ref, arm in zip(base, arms.swapaxes(0, 1), strict=True)]
    summary, passed = sleep_propensity.assess(y, g, parts, names)

    def gain(v):
        net = ((v >= 0.5) == y).sum(1) - ((base >= 0.5) == y).sum(1)
        ll = np.log(np.where(y, v / base, (1 - v) / (1 - base))).sum(1)
        return [round(float(net.mean()), 5), round(float(ll.mean()), 5)]

    true = np.array(gain(arms[0]))
    rng = np.random.default_rng(SEED + 1)
    _, code = np.unique(table.fare.to_numpy(), return_inverse=True)
    comparison = []
    for _ in range(31):
        signed = rng.integers(3, 33, size=code.max() + 1) * rng.choice([-1, 1], size=code.max() + 1)
        displaced = table.copy()
        displaced["fare"] += signed[code] / 100
        delta = contrasts(x, g, displaced)
        comparison.append(gain(shifted(0.25 * delta)))
    top = np.max(comparison, axis=0)
    print("actual", true, "controls", top)
    result = dict(
        protocol="8e0e28eb",
        panels=late_transfer.PANELS,
        order=["mean", "lower", "upper"],
        scores=summary,
        seed=SEED + 1,
        controls=comparison,
        metrics=["net", "log_gain"],
        advance=bool(passed and (true > top).all()),
        limits="The same outcomes influenced offset discovery and the decision to test the direction of the density ratio.",
    )
    (REPORT / "tariff_contrast.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--direct", action="store_true")
    with threadpool_limits(1):
        if parser.parse_args().direct:
            direct()
        else:
            run()
