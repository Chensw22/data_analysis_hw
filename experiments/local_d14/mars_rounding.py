"""Calibrate Mars and Earth service bills with rounding-aware peer densities, holding out price bands."""

import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from experiments.local_d14 import bill_ratios, payer_gap
from experiments.local_d14.mars_tariff import PRICES
from experiments.local_d14.roster_contrasts import (
    ART,
    CACHE,
    FEES,
    REPORT,
    align,
    compare,
    odds,
    paired,
    sha256,
)
from experiments.roster_cells_d14.audit import audit

SOURCE = CACHE / "payer_gap.npz"
SETTINGS = {
    "mars": (bill_ratios.MARS, 0.0078, PRICES),
    "earth": (bill_ratios.EARTH[0], bill_ratios.EARTH[2], np.array([805.0, 775.0, 789.58])),
}


def groups(g, bill, pool, active, peak, prices):
    # The first service payer defines the order's band. A retail-only order
    # uses its first complete payer when restricting the reference bank.
    band = np.full(g.max() + 1, -1, int)
    for use in (pool, active):
        rows = np.flatnonzero(use)
        order, ix = np.unique(g[rows], return_index=True)
        v = bill[rows[ix], None, None] * np.exp([-peak, 0, peak])[:, None]
        gap = abs(np.log(v / prices)).min(axis=1)
        band[order] = np.where(gap.min(axis=1) <= np.log(1.05), gap.argmin(axis=1), len(prices))
    return band[g]


def kernel(g, bill, counts, route, pool, active, offset):
    i, j = np.flatnonzero(active), np.flatnonzero(pool)
    scale = np.exp(offset)
    # Bound the window for the largest possible variance before forming pairs.
    center = scale * bill[i]
    width = 8 * np.sqrt((1 + scale**2) * counts[j].max() / 12)
    j = j[np.argsort(bill[j])]
    start = np.searchsorted(bill[j], center - width)
    length = np.searchsorted(bill[j], center + width, side="right") - start
    left = np.repeat(i, length)
    index = np.repeat(start - np.r_[0, np.cumsum(length)[:-1]], length) + np.arange(len(left))
    right = j[index]
    # Var(F_j - r F_i) under independent uniform rounding errors on each nonzero charge.
    d = bill[right] - scale * bill[left]
    variance = (counts[right] + scale**2 * counts[left]) / 12
    keep = (d**2 <= 64 * variance) & (g[left] != g[right])
    d, s, left, right = d[keep], variance[keep], left[keep], right[keep]
    density = np.exp(-0.5 * d**2 / s) / np.sqrt(2 * np.pi * s)

    def matrix(v):
        return csr_matrix((v, (left, right)), shape=(len(g), len(g)))

    return matrix(density), matrix(density * (route[left] == route[right]))


def inputs(x, g, region):
    peak, side, prices = SETTINGS[region]
    _, bill, service, mars, earth = bill_ratios.inputs(x, g)
    pool = mars if region == "mars" else earth
    active = pool & service
    fees = x[FEES].fillna(0).to_numpy(float)
    counts = (fees > 0).sum(axis=1)
    total = fees.sum(axis=1)
    cats = pd.get_dummies(x[["Deck", "Destination", "Side"]], dtype=float, dummy_na=True)
    raw = np.c_[
        np.log1p(fees) / 2,
        fees / np.maximum(1, total[:, None]),
        np.log1p(total),
        (x.Age.fillna(30).to_numpy() - 30) / 15,
        cats,
        np.log(np.bincount(g)[g]),
    ]
    route = x.Destination.fillna("?").to_numpy()
    graph = [
        kernel(g, bill, counts, route, pool, active, shift + d)
        for shift in (-peak, 0)
        for d in (-side, 0, side)
    ]
    return raw, graph, active, groups(g, bill, pool, active, peak, prices)


def enriched(raw, graph, bank):
    features = [raw]
    for kind in (0, 1):
        weights = np.stack([m[kind] @ bank for m in graph]).reshape(2, 3, len(raw))
        for z in [weights[:, 1], weights[:, 0] + weights[:, 2]]:
            low, same = np.log1p(z)
            diff = low - same
            features.extend([low, same, np.maximum(diff, 0), np.minimum(diff, 0)])
    return np.column_stack(features)


def profile(graph, use, band, n):
    # Holding out a whole price band removes potential neighbors at the observed
    # amount more often than at the shifted one. Measure this without labels.
    result = {}
    for label, idx in [("observed", 4), ("shifted", 1)]:
        K = graph[idx][0]
        full = K @ np.ones(len(use))
        train = K @ (np.arange(len(use)) < n)
        restricted = np.zeros(len(use))
        for k in np.unique(band[use]):
            q = np.flatnonzero((band == k) & use & (np.arange(len(use)) < n))
            restricted[q] = K[q] @ ((np.arange(len(use)) < n) & (band != k))
        result[label] = {
            key: round(float(v[:n][use[:n]].mean()), 4)
            for key, v in dict(full=full, training=train, other_bands=restricted).items()
        }
    return result


def fit(x, y, g, blocks, region="mars"):
    n = len(y)
    raw, graph, use, band = inputs(x, g, region)
    rich = enriched(raw, graph, np.ones(len(g)))
    panels = {}

    def estimate(tag, t, q):
        assert not np.intersect1d(g[t], g[q]).size and t.max() < n
        a, b = t[use[t]], q[use[q]]
        field = panels.setdefault(tag, np.full((3, len(g)), np.nan))
        assert np.isnan(field[:, q]).all()
        field[:, q] = 0
        bank = np.zeros(len(g))
        bank[t] = 1
        control = enriched(raw, graph, bank)
        for k, design in enumerate((raw, rich, control)):
            model = LogisticRegression(C=0.25, max_iter=500, tol=1e-8)
            field[k, b] = model.fit(design[a], y[a]).decision_function(design[b])

    for tag, t, q, _, _ in blocks:
        estimate(tag, t, q)
    for k in range(len(SETTINGS[region][2]) + 1):
        q = np.flatnonzero(band[:n] == k)
        t = np.flatnonzero(band[:n] != k)
        estimate("price", t, q)
    hist = align(panels, n)
    hist["price"] = panels["price"][:, :n]
    return use, band, hist, panels["full"][:, n:], profile(graph, use, band, n)


def describe(y, g, b, d, q):
    m = compare(y, b, d, q)
    m["rows"] = len(q)
    m["correct"] = int(((b[q] >= 0.5) == y[q]).sum()) + m["net"]
    delta = np.full(len(y), np.nan)
    delta[q] = d[q]
    m["orders"] = paired(g, y, b, delta)
    return m


def run(region, loaded, rerouted):
    x, y, g, ids, refs, _, blocks = loaded
    bands = [f"{p:g}" for p in SETTINGS[region][2]] + ["other"]
    n = len(y)
    with np.load(SOURCE) as z:
        for k, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[k], v)
        local = {k: z["chosen" if k == "mixed" else k] for k in payer_gap.PANELS}
    use, band, pred, full, mass = fit(x, y, g, blocks, region)
    eligible, test_rows = (608, 318) if region == "mars" else (1599, 774)
    assert use[:n].sum() == eligible and use[n:].sum() == test_rows
    result = dict(
        design="d9d01ef" if region == "mars" else "c11c866",
        source=sha256(SOURCE),
        method="Logistic regression C=0.25. Compare raw expenses and passenger characteristics against added Gaussian cross-order peer densities with per-pair rounding variance. Test whole booking folds and four held-out tariff groups.",
        limits="Exploratory feature family and population chosen from used labels. Only the independent classifier holds out whole price groups. The historical reference and payer_gap keep their earlier splits. Training-only restricts only the new density features. Rerouting removes a known calibration path, not all possible legacy dependence.",
        mean_density=mass,
        validation={},
        by_price={},
        agreement={},
    )
    for name, (base, rich, restricted) in pred.items():
        q = np.flatnonzero(use[:n] & np.isfinite(base))
        if name != "legacy":
            assert len(q) == eligible
        m = dict(
            full=describe(y, g, expit(base), rich - base, q),
            restricted=describe(y, g, expit(base), restricted - base, q),
        )
        if name in local:
            ref = local[name][:n]
            m["versus_local"] = describe(y, g, ref, rich - odds(ref), q)
        if name == "price":
            for j, k in enumerate(bands):
                u = q[band[q] == j]
                result["by_price"][k] = describe(y, g, expit(base), rich - base, u)
        result["validation"][name] = m
        print(name, {k: (v["correct"], v["net"], v["log_gain"]) for k, v in m.items()}, flush=True)
    official = refs["legacy"]
    for tag, base in [("original", official[:n]), ("rerouted", rerouted)]:
        comparison = {}
        q = np.flatnonzero(use[:n] & np.isfinite(base))
        for k, ref in local.items():
            # Both predictions for a training query are out of its own order.
            support = use[:n] & (pred[k][1] >= 0) & (ref[:n] >= 0.5) & (base < 0.5)
            d = np.where(support, 0.5 * (pred[k][1] + odds(ref[:n])) - odds(base), 0.0)
            comparison[k] = describe(y, g, base, d, q)
        result["agreement"][tag] = comparison
        print(tag, [(k, v["fixed"], v["harmed"]) for k, v in comparison.items()])
    a = local["aligned"][n:]
    test = official[n:]
    match = use[n:] & (a >= 0.5) & (full[1] >= 0) & (test < 0.5)
    first = pd.read_csv(ART / "proposal_d14_mars_ratio/submission.csv")
    np.testing.assert_array_equal(first.PassengerId, ids[n:])
    previous = first.Transported.to_numpy() != (test >= 0.5)
    other = use[n:] & (a >= 0.5) & (full[2] >= 0) & (test < 0.5)
    result["test"] = dict(
        restricted_total=int(other.sum()),
        changes=int(match.sum()),
        already_tested=int((match & previous).sum()),
        new=int((match & ~previous).sum()),
        confirmed_training_only=int((match & (full[2] >= 0)).sum()),
        independent_changes=int(np.sum(use[n:] & ((full[1] >= 0) != (test >= 0.5)))),
        local_changes=int(np.sum(use[n:] & ((a >= 0.5) != (test >= 0.5)))),
    )
    print(result["test"], result["by_price"])
    (REPORT / f"{region}_rounding.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        args = payer_gap.load()
        baseline = audit()[1]
        for region in SETTINGS:
            run(region, args, baseline)
