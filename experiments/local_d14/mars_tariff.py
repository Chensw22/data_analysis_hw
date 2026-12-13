"""Test the interaction of three frequent Mars bill levels with deck on retail-heavy bills."""

from itertools import permutations, product
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import nearby_services as parent
from experiments.local_d14.roster_contrasts import (
    CACHE,
    FEES,
    align,
    budgets,
    compare,
    evaluate,
    odds,
    profiles,
    score,
    sha256,
)

SOURCE = CACHE / "nearby_services.npz"
PRICES = np.array([1050.0, 1300.0, 2600.0])
FACTORS = (np.array([1.0, 0.91])[:, None] * np.array([0.992, 1.0, 1.008])).ravel()
CODES = np.array(["D", "E", "F", "?"])
PENALTY = 8


def load():
    x, y, g, ids, refs, hard, blocks = parent.load()
    with np.load(SOURCE) as z:
        for k, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[k], v)
        for k in parent.PANELS:
            p = z["chosen" if k == "mixed" else k]
            refs[k] = p
            hard &= (p[: len(y)] >= 0.5) != y
    assert hard.sum() == 772
    return x, y, g, ids, refs, hard, blocks


def inputs(x, g, radius=2, factors=FACTORS):
    c = profiles(x, g)[0]
    total, count, _, _ = budgets(x, g, c)
    amount = total + 0.5 * count
    price = (PRICES[:, None] * factors).ravel()
    gap = abs(amount[:, None] - price)
    i = np.flatnonzero((c == 2) & (gap.min(1) <= radius))
    band, shift = np.divmod(gap[i].argmin(1), len(factors))
    v = np.where(shift % 3 == 1, -1.0, 1.0)
    deck = x.Deck.fillna("?").to_numpy()[i]
    assert np.isin(deck, CODES).all()
    code = (deck[:, None] == CODES).argmax(1)
    amounts = x[FEES].to_numpy(float)[i]
    retail = amounts[:, 1:3].sum(1) > amounts[:, [0, 3, 4]].sum(1)
    return i, band, v, code, retail


def design(data, g, t, lookup=None, mode="both", target="retail"):
    i, band, v, deck, retail = data
    mask = np.isin(i, t)
    if mode == "price":
        deck = np.zeros_like(deck)
    if mode == "deck":
        band = np.zeros_like(band)
    key = band * len(CODES) + deck
    if lookup is None:
        query = key[None]
    else:
        query = band[None] * len(CODES) + lookup[:, band, deck]
    # Subtract all donors on the same order even in permuted deck controls.
    _, order = np.unique(g[i], return_inverse=True)
    k = len(CODES) * len(PRICES)
    count = (order.max() + 1) * k

    def aggregate(w):
        total = np.bincount(key, weights=w, minlength=k)
        own = np.bincount(order * k + key, weights=w, minlength=count)
        return total[query] - own[order[None] * k + query]

    z = aggregate(mask * v) / np.maximum(aggregate(mask), 1.0)
    if target == "retail":
        z[:, ~retail] = 0
    elif target == "personal":
        z[:, retail] = 0
    return z


def estimate(data, g, t, q, d, w, penalty=PENALTY, lookup=None, mode="both", target="retail"):
    i = data[0]
    a = design(data, g, t, lookup, mode, target)
    inv = np.full(len(g), -1)
    inv[i] = np.arange(len(i))
    use = inv[t] >= 0
    x = a[:, inv[t[use]]]
    beta = (x @ d[use]) / (penalty + x**2 @ w[use])
    asked = inv[q] >= 0
    return asked, beta[:, None] * a[:, inv[q[asked]]], beta


def fit(data, g, blocks, n, **opt):
    slopes, rows = {}, {}
    for k, t, q, d, w in blocks:
        assert not np.intersect1d(g[t], g[q]).size
        take, value, beta = estimate(data, g, t, q, d, w, **opt)
        slopes.setdefault(k, []).append(float(beta[0]))
        out = rows.setdefault(k, np.full(len(g), np.nan))
        out[q] = 0.0
        out[q[take]] = value[0]
    return (align(rows, n), rows["full"][n:]), slopes


def controls(data, g, blocks, y, refs, expected):
    n = len(y)
    maps = np.array(list(product([(*p, 3) for p in permutations(range(3))], repeat=3)))
    i = data[0]
    ix = i[i < n]
    inv = np.full(len(g), -1)
    inv[ix] = np.arange(len(ix))
    out = {}
    for k, t, q, d, w in blocks:
        if k not in ("fresh", "alt", "third", "block"):
            continue
        take, value, _ = estimate(data, g, t, q, d, w, lookup=maps)
        out.setdefault(k, np.full((len(maps), len(ix)), np.nan))[:, inv[q[take]]] = value
    hits = {}
    for k, d in dict(
        mixed=(out["fresh"] + out["alt"]) / 2, aligned=out["fresh"], third=out["third"], block=out["block"]
    ).items():
        p = odds(refs[k][ix])
        assert np.isfinite(d).all()
        inc = ((p + d >= 0) == y[ix]).sum(1) - ((p >= 0) == y[ix]).sum()
        ll = (np.logaddexp(0, p) - np.logaddexp(0, p + d) + y[ix] * d).sum(1)
        r = np.c_[inc, ll.round(3)]
        np.testing.assert_array_equal(r[0], expected[k])
        hits[k] = r[1:] >= r[0]
    hits["all_four"] = np.logical_and.reduce(list(hits.values()))
    return dict(alternatives=len(maps) - 1, at_least_observed={k: v.sum(0).tolist() for k, v in hits.items()})


def run():
    x, y, g, ids, refs, hard, blocks = load()
    n = len(y)
    data = inputs(x, g)
    main, slopes = fit(data, g, blocks, n)
    validation = evaluate(y, g, refs, hard, main)
    target = np.zeros(len(g), bool)
    target[data[0][data[-1]]] = True
    still = hard.copy()
    for k in parent.PANELS:
        still &= (odds(refs[k][:n]) + main[0][k] >= 0) != y
    for k, source in (("aligned", "fresh"), ("third", "third"), ("block", "block")):
        row = validation[k]
        row["by_fold"] = [
            compare(y, refs[k], main[0][k], q)["net"] for tag, _, q, _, _ in blocks if tag == source
        ]
        assert sum(row["by_fold"]) == row["net"]
    ablations = {k: fit(data, g, blocks, n, mode=k)[0] for k in ("price", "deck")}
    for k in ("all", "personal"):
        ablations[k] = fit(data, g, blocks, n, target=k)[0]
    for r in (1.5, 3):
        ablations[f"radius_{r}"] = fit(inputs(x, g, r), g, blocks, n)[0]
    alternate = np.exp([-0.0078, 0, 0.0078, -0.1017, -0.0939, -0.0861])
    ablations["log_scale"] = fit(inputs(x, g, factors=alternate), g, blocks, n)[0]
    for v in (4, 16):
        ablations[f"penalty_{v}"] = fit(data, g, blocks, n, penalty=v)[0]
    report = dict(
        method="Complete positive Mars bills. Sum plus half the nonzero count. Nearest of three frequent historical amounts times 1 or 0.91 and 0.992, 1 or 1.008, within two units. Mark the two outer multipliers +1 and the center -1. For retail-heavy matched bills use the training-only mean mark at this deck and unscaled price, omitting the entire booking, empty = 0. Fit one coefficient on inner tree residuals with penalty 8.",
        limits="Exploratory after earlier comparisons of fare grids, ages, scales, thresholds and service subgroups. Marks summarize observed amounts and do not establish actual ticket classes. Deck permutation controls do not repeat the search. Four panels reuse labels. Legacy lacks 161 rows.",
        source_sha256=sha256(SOURCE),
        amounts=PRICES.tolist(),
        scale_factors=FACTORS.tolist(),
        slopes=slopes,
        rows=dict(
            train=int(target[:n].sum()),
            test=int(target[n:].sum()),
            prior_common=int(hard.sum()),
            covered=int(hard[target[:n]].sum()),
            still_wrong=int(still.sum()),
        ),
        validation=validation,
        score_fields=["net", "log_gain"],
        ablations={k: score(y, refs, v) for k, v in ablations.items()},
        deck_permutations=controls(data, g, blocks, y, refs, score(y, refs, main)),
    )
    parent.save("mars_tariff", ids, y, g, refs, target, main, report, keys=parent.PANELS)
    for k, v in validation.items():
        print(k, v.get("correct"), v["net"], v["log_gain"], v.get("by_fold"))
    print(report["rows"], report["deck_permutations"], report["test"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
