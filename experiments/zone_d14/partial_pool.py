"""Estimate sparse passenger risks by averaging nested partitions.

All splits are pre-specified by registry fields. Siblings share a parent
probability. Integrate over whether to give each pair of siblings separate
rates, weighting the split by its marginal likelihood on training bookings.
"""

import numpy as np
import pandas as pd
from scipy.special import betaln, expit
from threadpoolctl import threadpool_limits
from experiments.exposure_d14.run import run
from experiments.local_d14.evaluate import ART, ROOT, odds
from experiments.zone_d14.run import FEES


def encode(ids, g):
    d = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{k}.csv", usecols=lambda c: c not in ("Name", "Transported"))
            for k in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(d.PassengerId, ids)
    home = d.HomePlanet.fillna(d.HomePlanet.groupby(g).transform("first"))
    x = d.Cabin
    awake = d.CryoSleep.eq(False).to_numpy()
    pay = d[FEES].gt(0).any(axis=1).to_numpy()
    population = ((home.eq("Earth") & x.str[0].eq("G")) | (home.eq("Mars") & x.str[0].eq("E"))).to_numpy(
        bool
    ) & ~pay
    mars = home.eq("Mars").to_numpy(bool)
    position = pd.to_numeric(x.str.split("/").str[1])
    position = position / position.groupby(x.str[0] + x.str[-1]).transform("max")
    count = np.bincount(g)[g]
    group_pay = np.bincount(g, weights=pay)[g] > 0
    young = d.Age.lt(13).to_numpy()
    p = position.fillna(0.5).to_numpy()
    # Model position through two offset grids. All cut points are fractions
    # of the observable cabin range, with no target-dependent boundaries.
    factors = dict(
        party=count > 1,
        payer=group_pay,
        child=young,
        awake=awake,
        side=x.str[-1].eq("S").to_numpy(),
        route=d.Destination.eq("TRAPPIST-1e").to_numpy(),
        young=d.Age.lt(23).to_numpy(),
        home=mars,
    )
    return (population, factors, p, g), mars


def tree(t, q, y, weight, fields, shrink):
    out = np.full(len(q), np.nan)

    def visit(rows, index, depth, prior):
        z = weight[rows]
        pos = z @ y[rows]
        neg = z.sum() - pos
        a, b = shrink * prior, shrink * (1 - prior)
        prob = (a + pos) / (a + b + pos + neg)
        ll = betaln(a + pos, b + neg) - betaln(a, b)
        if depth == len(fields) or len(rows) < 5:
            out[index] = prob
            return ll
        field = fields[depth]
        left = field[rows]
        test = field[q[index]]
        if not left.any() or left.all():
            return visit(rows, index, depth + 1, prior)
        # Evaluate split likelihood under a common prior. Prediction toward
        # the pooled rate is achieved by averaging over split and stop paths.
        child = visit(rows[left], index[test], depth + 1, prior) + visit(
            rows[~left], index[~test], depth + 1, prior
        )
        split = expit(child - ll)
        out[index] = prob * (1 - split) + split * out[index]
        return np.logaddexp(child, ll) - np.log(2.0)

    visit(t, np.arange(len(q)), 0, 0.5)
    assert np.isfinite(out).all()
    return out


def corrections(design, mars, y, t, q, p):
    population, features, position, g = design
    rows = t[population[t]]
    index = np.flatnonzero(population[q])
    ask = q[index]
    unit = np.ones(len(g))
    balanced = 1 / np.sqrt(np.maximum(1, np.bincount(g[rows], minlength=g.max() + 1)[g]))
    permutations = [
        ("awake", "party", "payer", "child", "route"),
        ("party", "child", "awake", "payer", "young"),
        ("payer", "awake", "route", "party", "child"),
    ]
    estimates = {}
    for mode, w in [("passenger", unit), ("booking", balanced)]:
        series = []
        for offset in (-0.0625, 0.0625):
            where = np.clip(position + offset, 0.0, 0.99999)
            geography = [(where * 2**k).astype(int) % 2 == 1 for k in (1, 2, 3, 4)]
            for order in permutations:
                demo = [features[i] for i in order]
                for fields in (
                    geography[:2] + demo[:2] + geography[2:] + demo[2:],
                    demo[:2] + geography + demo[2:],
                ):
                    series.append(tree(rows, ask, y, w, [mars, features["side"], *fields], 6.0))
        raw = odds(np.mean(series, axis=0)) - odds(p[index])
        for name, use in [("mars", mars[ask]), ("earth", ~mars[ask]), ("both", np.ones(len(ask), bool))]:
            d = np.zeros(len(q))
            d[index] = 0.5 * raw * use
            estimates[mode + "_" + name] = d
    return estimates


if __name__ == "__main__":
    with threadpool_limits(1):
        run(encode, corrections, ART / "partial_pool_d14")
