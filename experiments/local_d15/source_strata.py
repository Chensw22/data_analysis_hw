"""Share price frequencies using historical ticket sizes and age bands, without outcomes."""

import json

import numpy as np
from scipy.sparse import csr_matrix, hstack
from threadpoolctl import threadpool_limits

from experiments.bills_d14 import fare_source
from experiments.local_d15 import grid_prices as gp

pt, ap, pp, jf = gp.pt, gp.ap, gp.pp, gp.jf
PROTOCOL = "c4297de2"
CACHED = gp.CACHED.parents[1] / PROTOCOL / "ratio.npz"
NAMES = ("reference", "share", "age", "ticket", "grouped_only", "shuffled")
SEED = 20270325


def public_table():
    # Same verified historical pricing source as port_lattice, reduced before analysis.
    f = fare_source.source()
    f["band"] = np.where(f.age.isna(), 4, np.digitize(f.age, [13, 18, 25]))
    f["alone"] = f.party == 1
    cols = ["pclass", "fare", "embarked"]
    records = f.groupby(cols + ["band", "alone"], dropna=False).size().rename("count").reset_index()
    original = pt.port_lattice.counts()
    check = records.groupby(cols, dropna=False)["count"].sum().reset_index()
    np.testing.assert_array_equal(check.fillna("?").to_numpy(), original.fillna("?").to_numpy())
    return records, original


def strata(h, records, support):
    sub = records[records.pclass == 3 - h]
    route = sub.embarked.fillna("S").map(dict(zip("CQS", ap.ROUTE[h], strict=True))).to_numpy(float)
    valid = np.isfinite(route)
    sub = sub[valid]
    fare = 1000 * np.log(100 * sub.fare.to_numpy()) - route[valid]
    centers = fare[:, None, None] - ap.AGE[h, None, :, None] - np.array([0.0, ap.PEAK[h]])
    count = sub["count"].to_numpy()
    idx = np.repeat(np.searchsorted(support, centers.reshape(-1, 6)), count, axis=0)
    np.testing.assert_array_equal(support[idx], np.repeat(centers.reshape(-1, 6), count, axis=0))
    band, ticket = [np.repeat(sub[key].to_numpy(int), count) for key in ("band", "alone")]
    both = 2 * band + ticket
    rng = np.random.default_rng(SEED + h)
    marks = dict(share=both, age=band, ticket=ticket, grouped_only=both, shuffled=rng.permutation(both))
    return idx, marks


def project(idx, field, K, prior, free):
    _, label = np.unique(field, return_inverse=True)
    j = (6 * label[:, None] + np.arange(6)).ravel()
    freq = np.bincount(j)
    assert freq.min() > 0
    distrib = csr_matrix((1 / freq[j], (idx.ravel(), j)), shape=(len(prior) - 1, len(freq)))
    mass = 0.9 * freq / freq.sum()
    np.testing.assert_allclose(distrib @ mass, prior[:-1], atol=1e-14, rtol=0)
    weights = np.r_[free * prior[:-1] if free else [], (1 - free) * mass, prior[-1]]
    mats = []
    for m in K:
        parts = [m[:, :-1]] if free else []
        parts.extend([m[:, :-1] @ distrib, m[:, -1]])
        A = hstack(parts, format="csr")
        np.testing.assert_allclose(A @ weights, m @ prior, atol=1e-12, rtol=0)
        mats.append(A)
    return mats, weights


def planet(h, raw, table, groups, z, w, fold):
    support, prior = pt.catalog(h, table, "paired")
    peak = ap.PEAK[h]
    K = pt.densities(z, np.hypot(w, 0.15), peak, support, prior)
    idx, marks = strata(h, raw, support)
    data = [(K, prior)] + [
        project(idx, field, K, prior, 0 if key == "grouped_only" else 0.5) for key, field in marks.items()
    ]
    bank = pp.kernels(groups, z, w, peak)
    scores = np.empty((len(NAMES), len(z)))
    ratios = np.empty((2, len(z)))
    diagnostics = []
    for k in range(4):
        train = fold != k
        ask = ~train
        assert not np.intersect1d(groups[train], groups[ask]).size
        for j, (mats, weights) in enumerate(data):
            theta, mix = pt.fit(mats, weights, np.flatnonzero(train))
            if j == 1:
                diagnostics.append(
                    dict(
                        rows=int(ask.sum()),
                        grouped=float(theta[len(prior) - 1 : -1].sum()),
                        broad=float(theta[-1]),
                        high=float(mix),
                    )
                )
                # Independently sum fractional counts across original tickets on three held queries.
                mark = marks["share"]
                _, label = np.unique(mark, return_inverse=True)
                shares = theta[len(prior) - 1 : -1].reshape(-1, 6)
                values = shares[label] / np.bincount(label)[label, None]
                test = np.flatnonzero(ask)[[0, ask.sum() // 2, -1]]
                for m, ext in zip(K, mats, strict=True):
                    a = m[test].toarray()
                    direct = (
                        a[:, :-1] @ theta[: len(prior) - 1]
                        + a[:, -1] * theta[-1]
                        + (a[:, idx] * values).sum((1, 2))
                    )
                    np.testing.assert_allclose(direct, ext[test] @ theta, atol=1e-12, rtol=0)
            tab = np.stack([m @ theta for m in mats])
            low, high = pp.densities(groups, z, peak, bank, tab, mix, train, 0.5)[:, ask]
            scores[j, ask] = np.log((1 - mix) * low + mix * high)
            if j < 2:
                ratios[j, ask] = np.log(high / low)
    total = np.stack([scores[:, fold == k].sum(1) for k in range(4)], axis=1)
    return total, ratios, diagnostics


def run():
    x, g, ids = jf.roster()
    raw, table = public_table()
    old = json.loads((pt.REPORT / "peer_prices.json").read_text())["by_fold_log_density"]
    orders, inv = np.unique(g, return_inverse=True)
    f = (np.random.default_rng(pt.SEED).permutation(len(orders)) % 4)[inv]
    ratios = np.full((2, len(g)), np.nan)
    scores = []
    groups = []
    detail = {}
    for h, i, L, w, a, r, _ in ap.inputs(x, g):
        home = ap.HOME[h]
        z = L - ap.AGE[h, a] - ap.ROUTE[h, r]
        totals, ratios[:, i], diag = planet(h, raw, table, g[i], z, w, f[i])
        np.testing.assert_allclose(totals[0], old[home]["combined"], atol=0.000051, rtol=0)
        delta = totals - totals[0]
        detail[home] = dict(
            rows=len(i),
            fold_log_density=totals.round(6).tolist(),
            gain=delta.sum(1).round(6).tolist(),
            fits=diag,
        )
        print(home, delta.sum(1).round(3), delta[1].round(3), flush=True)
        groups.append(i)
        scores.append(delta)
    np.testing.assert_array_equal(np.isfinite(ratios).sum(1), [6456, 6456])

    def passes(d):
        return bool(d[1].sum() > max(0, d[-1].sum()) and (d[1] > 0).sum() >= 3)

    main = passes(scores[0] + scores[1])
    europa = passes(scores[2])
    report = dict(
        protocol=PROTOCOL,
        source=fare_source.DIGEST,
        methods=NAMES,
        details=detail,
        seed=SEED,
        pass_density=main,
        europa_density=europa,
        limits="Public fares grouped by reported age and ticket size. No historical outcomes, competition outcomes or names. Current bills split by booking.",
    )
    if main or europa:
        for j, rows in enumerate(groups):
            if not (europa if j == 2 else main):
                ratios[1, rows] = ratios[0, rows]
        CACHED.parent.mkdir(exist_ok=True)
        np.savez_compressed(CACHED, ids=ids, groups=g, fold=f, ratios=ratios)
        report["sha256"] = gp.sha256(CACHED)
    print(main, europa, flush=True)
    (jf.REPORT / "source_strata.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
