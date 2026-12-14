"""Evaluate two-sided peer price density in the Earth food-majority subset."""

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.local_d14 import bill_ratios, mars_rounding, payer_gap
from experiments.local_d14.child_gap import PANELS, save
from experiments.local_d14.ratio_extension import training_only
from experiments.local_d14.roster_contrasts import (
    CACHE,
    FEES,
    align,
    compare,
    evaluate,
    odds,
    score,
    sha256,
    signals,
)

SOURCE = CACHE / "payer_gap.npz"
SEED = 20270118


def load():
    x, y, g, ids, refs, hard, blocks = payer_gap.load()
    with np.load(SOURCE) as z:
        for k, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[k], v)
        for k in PANELS:
            refs[k] = z["chosen" if k == "mixed" else k]
            hard &= (refs[k][: len(y)] >= 0.5) != y
    assert hard.sum() == 658
    return x, y, g, ids, refs, hard, blocks


def design(x, g):
    _, bill, service, _, earth = bill_ratios.inputs(x, g)
    fees = x[FEES].fillna(0).to_numpy(float)
    target = earth & ~service & (fees[:, 1] >= fees[:, 2])
    spend = fees[:, [0, 3, 4]].sum(axis=1)
    share = spend / np.maximum(1, fees.sum(axis=1))
    weights = {f"share_{m}": np.minimum(1, share * m) for m in (2, 3, 4, 5, 6, 8, 10, 15, 20)}
    weights.update({f"amount_{m}": np.minimum(1, spend / m) for m in (50, 75, 100, 125, 150, 175, 200)})
    counts = (fees > 0).sum(axis=1)
    routes = x.Destination.fillna("?").to_numpy()
    peak, step, _ = mars_rounding.SETTINGS["earth"]

    def side(center):
        return sum(
            mars_rounding.kernel(g, bill, counts, routes, earth, target, center + offset)[0]
            for offset in (-step, 0, step)
        )

    left, right = side(-peak), side(peak)

    def build(bank):
        diff = np.log1p(left @ bank) - np.log1p(right @ bank)
        return np.stack(list(weights.values())) * diff

    return build, list(weights), target


def estimate(z, t, q, d, w):
    b = z[t] @ d / (16 + z[t] ** 2 @ w)
    return z[q] * b, dict(slope=round(float(b), 6))


def reselect(z, labels, blocks, n):
    shifts = {}
    winners = []
    for tag, t, q, d, w in blocks:
        a = z[:, t]
        idx, b = payer_gap.select(a @ d, a**2 @ w)
        winners.append(dict(panel=tag, rule=labels[idx]))
        shifts.setdefault(tag, np.full(z.shape[1], np.nan))[q] = b * z[idx, q]
    return (align(shifts, n), shifts["full"][n:]), winners


def run():
    x, y, g, ids, refs, hard, blocks = load()
    n = len(y)
    build, labels, target = design(x, g)
    rows = build(np.ones(len(g)))
    idx = labels.index("amount_100")
    z = rows[idx]
    assert np.all(z[~target] == 0)
    main = signals(z, blocks, n, 16)
    stats = evaluate(y, g, refs, hard, main)
    before, after = np.ones((2, n), bool)
    for k in PANELS:
        before &= (refs[k][:n] >= 0.5) != y
        after &= (odds(refs[k][:n]) + main[0][k] >= 0) != y
        if k != "mixed":
            tag = "fresh" if k == "aligned" else k
            folds = [compare(y, refs[k], main[0][k], q)["net"] for name, _, q, _, _ in blocks if name == tag]
            assert sum(folds) == stats[k]["net"]
            stats[k]["by_fold"] = folds
        print(k, stats[k]["correct"], stats[k]["accuracy"], stats[k]["orders"]["interval"], flush=True)
    nested, winners = reselect(rows, labels, blocks, n)
    controls = dict(
        training_only=score(y, refs, training_only(len(g), lambda t: build(t)[idx], blocks, n)),
        without_test=score(y, refs, signals(build(np.arange(len(g)) < n)[idx], blocks, n, 16)),
        reselected=score(y, refs, nested),
        **{
            name: score(y, refs, signals(rows[labels.index(name)], blocks, n, 16))
            for name in ("amount_75", "amount_125", "share_5")
        },
    )

    def moves(base):
        b = base[n:]
        return int(((odds(b) + main[1] >= 0) != (b >= 0.5)).sum())

    result = dict(
        method="Earth complete bills with FoodCourt >= ShoppingMall and FoodCourt + ShoppingMall >= other charges. Use log1p cross-booking rounding densities at -0.0221 minus +0.0221. Each includes both ±0.11495 flanks. Multiply by min(1, other charges / 100) and estimate a single slope with penalty 16.",
        limits="Over 500 related contrasts and filters explored. Only the 16 final weights enter the fold-local selection control. Full unlabeled features used for the main model. The extra tree partition was specified in fe2635c after main-panel screening. All partitions reuse labels.",
        source=sha256(SOURCE),
        before=int(before.sum()),
        after=int(after.sum()),
        recovered=int((before & ~after).sum()),
        introduced=int((after & ~before).sum()),
        persistent_before=int(hard.sum()),
        persistent_after=int((hard & after).sum()),
        train_eligible=int(target[:n].sum()),
        test_eligible=int(target[n:].sum()),
        test_changes=moves(refs["aligned"]),
        legacy_changes=moves(refs["legacy"]),
        full_slope=float(main[1] @ z[n:] / (z[n:] @ z[n:])),
        score_fields=["net", "log_gain"],
        validation=stats,
        controls=controls,
        selection=winners,
        trees=payer_gap.additional(x, y, g, ids, z, seed=SEED, estimator=estimate),
    )
    save("food_density", ids, y, g, refs, z, main, result, keys=PANELS)
    print(result["test"], result["after"], result["persistent_after"], controls["training_only"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
