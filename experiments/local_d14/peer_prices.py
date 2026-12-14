"""Deconvolve other passengers' aligned, rounded charges using only visible fields."""

import json
import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from experiments.local_d14 import paired_tariffs as pt
from experiments.local_d14.paired_tariffs import REPORT, ap, pa

SOURCES = ("combined", "bills", "catalogue")


def kernels(groups, z, w, peak):
    result = []
    for delta in (-peak, 0, peak):
        i, j, k = ap.neighbors(groups, z, w, delta)
        s = np.sqrt(w[i] ** 2 + w[j] ** 2 + 0.15**2)
        result.append(csr_matrix((k / (np.sqrt(2 * np.pi) * s), (i, j)), shape=(len(z), len(z))))
    return result


def densities(groups, z, peak, kernels, tab, mix, train, share):
    low, same, high = kernels
    offset = np.array([0.0, peak])[:, None]
    wide = np.exp(-0.5 * ((z - offset - z[train].mean()) / 700) ** 2) / (700 * np.sqrt(2 * np.pi))
    counts = np.bincount(groups[train], minlength=groups.max() + 1)
    size = train.sum() - counts[groups]
    weights = np.where(train, mix, 0.0)
    for step in range(17):
        plain = train - weights
        peer = np.array([same @ plain + high @ weights, low @ plain + same @ weights])
        model = share * (0.95 * peer / size + 0.05 * wide) + (1 - share) * tab
        if step == 16:
            return model
        post = mix * model[1] / ((1 - mix) * model[0] + mix * model[1])
        weights[train] = (weights[train] + post[train]) / 2


def features(x, g):
    table = pt.port_lattice.counts()
    orders, code = np.unique(g, return_inverse=True)
    fold = (np.random.default_rng(pt.SEED).permutation(len(orders)) % 4)[code]
    result = np.full((len(SOURCES), len(g)), np.nan)
    checks = {}
    for h, i, L, w, a, r, _ in ap.inputs(x, g):
        z = L - ap.AGE[h, a] - ap.ROUTE[h, r]
        peak = ap.PEAK[h]
        support, prior = pt.catalog(h, table, "paired")
        K = pt.densities(z, np.hypot(w, 0.15), peak, support, prior)
        B = kernels(g[i], z, w, peak)
        ll = np.zeros((3, 4))
        for k in range(4):
            t = fold[i] != k
            q = ~t
            assert not np.intersect1d(g[i[t]], g[i[q]]).size
            theta, mix = pt.fit(K, prior, np.flatnonzero(t))
            cat = np.array([m @ theta for m in K])
            both, peer = (densities(g[i], z, peak, B, cat, mix, t, share) for share in (0.5, 1.0))
            for j, m in enumerate([both, peer, cat]):
                result[j, i[q]] = np.log(m[1, q] / m[0, q])
                ll[j, k] = np.log((1 - mix) * m[0, q] + mix * m[1, q]).sum()
        name = ap.HOME[h]
        checks[name] = {key: row.round(4).tolist() for key, row in zip(SOURCES, ll, strict=True)}
        print(name, ll.sum(1).round(3), flush=True)
    assert (np.isfinite(result).sum(1) == 6456).all()
    return result, checks


def run():
    x, y, g, ids = pt.booking3.load_manifest()
    columns, checks = features(x, g)
    prior = json.loads((REPORT / "paired_tariffs.json").read_text())
    for h, stats in checks.items():
        assert stats["catalogue"] == [row[1] for row in prior["diagnostic"][h]["paired"]["by_fold"]]
    fields = dict(pa.inputs(x, g))
    values = [pt.panel(k, y, g, ids, fields, columns) for k in pt.late_transfer.PANELS]
    i = values[0][0]
    for mask, _, _ in values:
        np.testing.assert_array_equal(mask, i)
    native, _ = pt.sleep_propensity.assess(
        y[i], g[: len(y)][i], [p[1] for p in values], ("combined", "replace", "bills", "catalogue")
    )
    transfer, ok = pt.sleep_propensity.assess(
        y, g, [p[2] for p in values], ("half", "full", "replace", "bills", "catalogue")
    )
    assert transfer["catalogue"] == prior["transfer"]["half"]
    assert native["catalogue"] == prior["native"]["paired"]
    gain = sum(sum(v["combined"]) - sum(v["catalogue"]) for v in checks.values())
    report = dict(
        protocol="a96bbe74",
        panels=pt.late_transfer.PANELS,
        order=["mean", "lower", "upper"],
        by_fold_log_density=checks,
        log_density_gain=round(gain, 4),
        native=native,
        transfer=transfer,
        advance=bool(ok and gain > 0),
        limits="Development splits share outcomes. Peer updates use no labels. Only the held out orders are excluded from the fitted catalogue as a whole.",
    )
    (REPORT / "peer_prices.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
