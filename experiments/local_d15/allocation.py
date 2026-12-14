"""Simulate complete itemised expenses without reading any Transported values."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d14.joint_prices import amounts, missing_share
from experiments.local_d14.roster_contrasts import FEES, ROOT
from experiments.local_d15.child_sleep import REPORT

REPEATS = 999
NAMES = ("Earth", "Mars", "Europa")
FAMILIES = ("marginal", "context", "neutrality", "party")
TRI = np.triu_indices(5)
OFF = np.where(~np.eye(5, dtype=bool))


def data():
    cols = ["PassengerId", "HomePlanet", "Age", "Destination", "Cabin", "VIP", *FEES]
    a, b = [pd.read_csv(ROOT / f"data/official/{name}.csv", usecols=cols) for name in ("train", "test")]
    x = pd.concat([a, b], ignore_index=True)
    x["order"] = x.PassengerId.str[:4].astype(int)
    x["size"] = x.groupby("order").PassengerId.transform("size")
    x["seat"] = x.PassengerId.str[-2:].astype(int)
    x["deck"] = x.Cabin.str[0]
    x["side"] = x.Cabin.str[-1]
    x["age"] = pd.cut(x.Age, [-1, 12, 17, 24, 39, 59, 100])
    return x[x[FEES].sum(axis=1, min_count=5) > 0], len(a)


def context(x, budget):
    x = x.copy()
    x["quintile"] = pd.qcut(budget, 5, labels=False)
    cols = []
    names = []
    for field in ["age", "Destination", "deck", "side", "VIP", "size", "seat", "quintile"]:
        vals = x[field].astype("string").fillna("?").to_numpy()
        for v in np.unique(vals):
            chosen = vals == v
            if 50 <= chosen.sum() <= len(x) - 50:
                cols.append(chosen / chosen.sum() - 1 / len(x))
                names.append(field + "=" + v)
    return np.stack(cols), names


def pairs(g):
    # One unordered pair per two distinct payers; later take both directions equally.
    i, j = [], []
    for group in np.unique(g):
        p = np.flatnonzero(g == group)
        if len(p) > 1:
            a, b = np.triu_indices(len(p), 1)
            i.extend(p[a])
            j.extend(p[b])
    return np.array(i, dtype=int), np.array(j, dtype=int)


def measurements(a, weights, ij):
    frac = a / a.sum(1, keepdims=True)
    fields = np.column_stack((frac, a == 0))
    core = np.r_[fields.mean(0), (frac.T @ frac)[TRI] / len(frac)]
    group = (weights @ fields).ravel()
    centered = frac - frac.mean(0)
    order = np.zeros((5, 5))
    for k in range(5):
        other = np.arange(5) != k
        m = a[:, other]
        leaders = m == m.max(1)[:, None]
        order[k, other] = (centered[:, k] / leaders.sum(1)) @ leaders / len(a)
    i, j = ij
    party = centered[i].T @ centered[j]
    return (core, group, order[OFF], ((party + party.T) / (2 * len(i)))[TRI])


def simulated(x, seed):
    rng = np.random.default_rng(seed)
    columns = [[], [], [], []]
    values = []
    counts = {}
    for name, alpha in zip(NAMES, missing_share.ALPHA, strict=True):
        loc = x[x.HomePlanet == name]
        a = loc[FEES].to_numpy(float)
        budget = amounts(a, alpha, True)[0]
        w, cols = context(loc, budget)
        ij = pairs(loc.order.to_numpy())
        assert len(ij[0]) > 0 and budget.min() > 5
        counts[name] = dict(rows=len(a), pairs=len(ij[0]), levels=len(cols))
        fields = [prefix + "_" + label for prefix in ("mean", "zero") for label in FEES]
        interactions = [FEES[i] + "*" + FEES[j] for i, j in zip(*TRI, strict=True)]
        names = [
            fields + interactions,
            [c + "/" + v for c in cols for v in fields],
            [FEES[i] + "/other_max=" + FEES[j] for i, j in zip(*OFF, strict=True)],
            interactions,
        ]
        for j, v in enumerate(names):
            columns[j].extend(name + "/" + u for u in v)
        draw = [measurements(a, w, ij)]
        for _ in range(REPEATS):
            charge = np.floor(budget[:, None] * rng.dirichlet(alpha, len(a)))
            draw.append(measurements(charge, w, ij))
        values.append([np.stack(z) for z in zip(*draw, strict=True)])
        print(name, counts[name], flush=True)
    return columns, [np.hstack(v) for v in zip(*values, strict=True)], counts


def metrics(z, names):
    def upper(stat):
        return float(np.mean(stat >= stat[0]))

    maximum = np.max(np.abs(z), axis=1)
    square = np.sum(z * z, axis=1)
    best = np.argmax(np.abs(z[0]))
    return dict(
        n=len(names),
        strongest=names[best],
        z=round(float(z[0, best]), 4),
        max_tail=upper(maximum),
        sum_squares=round(float(square[0]), 3),
        sum_tail=upper(square),
    )


def summarize(names, values, counts):
    stats = {}
    normalized = {}
    for kind, cols, raw in zip(FAMILIES, names, values, strict=True):
        sd = raw[1:].std(axis=0, ddof=1)
        assert (sd > 0).all() and len(cols) == len(sd)
        z = (raw - raw[1:].mean(axis=0)) / sd
        stats[kind] = metrics(z, cols)
        normalized.update(zip([kind + "/" + k for k in cols], z.T, strict=True))
    stats["all"] = metrics(np.stack(list(normalized.values()), axis=1), list(normalized))
    return dict(coverage=counts, comparisons=stats), normalized


def run():
    x, n = data()
    assert x.HomePlanet.notna().sum() == 6591
    summary, _ = summarize(*simulated(x, 20270212))
    print(summary["comparisons"], flush=True)
    main = summary["comparisons"]["all"]
    advance = min(main["max_tail"], main["sum_tail"]) < 0.05
    result = dict(
        protocol="8a69d7bb",
        repeats=REPEATS,
        combined=summary,
        advance=advance,
        limits="No transport labels. Conditional on moment-corrected observed budgets. The estimated parameters and totals are not independently known. Simulation tails are diagnostic.",
    )
    if advance:
        key = main["strongest"]
        for h, (label, mask) in enumerate([("train", x.index < n), ("test", x.index >= n)]):
            check, aux = summarize(*simulated(x.loc[mask], 20270213 + h))
            check["combined_strongest_z"] = round(float(aux[key][0]), 4) if key in aux else None
            result[label] = check
            print(label, check, flush=True)
    (REPORT / "allocation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
