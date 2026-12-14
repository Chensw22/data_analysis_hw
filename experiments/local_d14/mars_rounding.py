"""Calibrate Mars service bills with rounding-aware peer densities, holding out price bands."""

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
PEAK = bill_ratios.MARS
BANDS = [*map(lambda v: str(int(v)), PRICES), "other"]


def groups(g, bill, mars, active):
    # The first service payer defines the order's band. A retail-only order
    # uses its first complete payer when restricting the reference bank.
    band = np.full(g.max() + 1, -1, int)
    for use in (mars, active):
        rows = np.flatnonzero(use)
        order, ix = np.unique(g[rows], return_index=True)
        v = bill[rows[ix], None, None] * np.exp([-PEAK, 0, PEAK])[:, None]
        gap = abs(np.log(v / PRICES)).min(axis=1)
        band[order] = np.where(gap.min(axis=1) <= np.log(1.05), gap.argmin(axis=1), len(PRICES))
    return band[g]


def kernel(g, bill, counts, route, mars, active, offset):
    i, j = np.flatnonzero(active), np.flatnonzero(mars)
    scale = np.exp(offset)
    # Var(F_j - r F_i) under independent uniform rounding errors on each nonzero charge.
    d = bill[j] - scale * bill[i, None]
    variance = (counts[j] + scale**2 * counts[i, None]) / 12
    a, b = np.nonzero((d**2 <= 64 * variance) & (g[i, None] != g[j]))
    s = variance[a, b]
    density = np.exp(-0.5 * d[a, b] ** 2 / s) / np.sqrt(2 * np.pi * s)
    left, right = i[a], j[b]

    def matrix(v):
        return csr_matrix((v, (left, right)), shape=(len(g), len(g)))

    return matrix(density), matrix(density * (route[left] == route[right]))


def inputs(x, g):
    _, bill, service, mars, _ = bill_ratios.inputs(x, g)
    active = mars & service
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
        kernel(g, bill, counts, route, mars, active, shift + d)
        for shift in (-PEAK, 0)
        for d in (-0.0078, 0, 0.0078)
    ]
    return raw, graph, active, groups(g, bill, mars, active)


def enriched(raw, graph, bank):
    features = [raw]
    for kind in (0, 1):
        weights = np.stack([m[kind] @ bank for m in graph]).reshape(2, 3, len(raw))
        for z in [weights[:, 1], weights[:, 0] + weights[:, 2]]:
            low, same = np.log1p(z)
            diff = low - same
            features.extend([low, same, np.maximum(diff, 0), np.minimum(diff, 0)])
    return np.column_stack(features)


def fit(x, y, g, blocks):
    n = len(y)
    raw, graph, use, band = inputs(x, g)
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
    for k in range(len(BANDS)):
        q = np.flatnonzero(band[:n] == k)
        t = np.flatnonzero(band[:n] != k)
        estimate("price", t, q)
    hist = align(panels, n)
    hist["price"] = panels["price"][:, :n]
    return use, band, hist, panels["full"][:, n:]


def describe(y, g, b, d, q):
    m = compare(y, b, d, q)
    m["rows"] = len(q)
    m["correct"] = int(((b[q] >= 0.5) == y[q]).sum()) + m["net"]
    delta = np.full(len(y), np.nan)
    delta[q] = d[q]
    m["orders"] = paired(g, y, b, delta)
    return m


def run():
    x, y, g, ids, refs, _, blocks = payer_gap.load()
    n = len(y)
    with np.load(SOURCE) as z:
        for k, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[k], v)
        local = {k: z["chosen" if k == "mixed" else k] for k in payer_gap.PANELS}
    use, band, pred, full = fit(x, y, g, blocks)
    assert use[:n].sum() == 608 and use[n:].sum() == 318
    result = dict(
        design="d9d01ef",
        source=sha256(SOURCE),
        method="Logistic regression C=0.25. Compare raw expenses and passenger characteristics against added Gaussian cross-order peer densities with per-pair rounding variance. Test whole booking folds and four held-out tariff groups.",
        limits="Exploratory feature family and population chosen from used labels. Only the independent classifier holds out whole price groups. The historical reference and payer_gap keep their earlier splits. Training-only restricts only the new density features. Rerouting removes a known calibration path, not all possible legacy dependence.",
        validation={},
        by_price={},
        agreement={},
    )
    for name, (base, rich, restricted) in pred.items():
        q = np.flatnonzero(use[:n] & np.isfinite(base))
        if name != "legacy":
            assert len(q) == 608
        m = dict(
            full=describe(y, g, expit(base), rich - base, q),
            restricted=describe(y, g, expit(base), restricted - base, q),
        )
        if name in local:
            ref = local[name][:n]
            m["versus_local"] = describe(y, g, ref, rich - odds(ref), q)
        if name == "price":
            for j, k in enumerate(BANDS):
                u = q[band[q] == j]
                result["by_price"][k] = describe(y, g, expit(base), rich - base, u)
        result["validation"][name] = m
        print(name, {k: (v["correct"], v["net"], v["log_gain"]) for k, v in m.items()}, flush=True)
    official = refs["legacy"]
    rerouted = audit()[1]
    for tag, base in [("original", official[:n]), ("rerouted", rerouted)]:
        comparison = {}
        q = np.flatnonzero(use[:n] & np.isfinite(base))
        for k, ref in local.items():
            # Both predictions for a training query are out of its own order.
            support = (pred[k][1] >= 0) & (ref[:n] >= 0.5) & (base < 0.5)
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
    result["test"] = dict(
        changes=int(match.sum()),
        already_tested=int((match & previous).sum()),
        new=int((match & ~previous).sum()),
        confirmed_training_only=int((match & (full[2] >= 0)).sum()),
        independent_changes=int(np.sum(use[n:] & ((full[1] >= 0) != (test >= 0.5)))),
        local_changes=int(np.sum(use[n:] & ((a >= 0.5) != (test >= 0.5)))),
    )
    print(result["test"], result["by_price"])
    (REPORT / "mars_rounding.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
