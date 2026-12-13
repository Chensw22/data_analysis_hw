"""Explore separated Mars slopes and matching Earth food purchases to personal-service bills."""

import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import bill_ratios as parent, mars_ratio
from experiments.local_d14.child_gap import PANELS, save
from experiments.local_d14.roster_contrasts import (
    CACHE,
    FEES,
    align,
    combine,
    compare,
    evaluate,
    odds,
    score,
    sha256,
    signals,
)

SOURCE = CACHE / "bill_ratios.npz"
PEAK = 0.09360


def load():
    x, y, g, ids, refs, hard, blocks = parent.load()
    with np.load(SOURCE) as data:
        for k, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(data[k], v)
        for k in PANELS:
            p = data["chosen" if k == "mixed" else k]
            refs[k] = p
            hard &= (p[: len(y)] >= 0.5) != y
    assert hard.sum() == 701
    return x, y, g, ids, refs, hard, blocks


def food(x, data, radius=0.5, ref=None, mall=False):
    g, value, service, _, earth = data
    fees = x[FEES].to_numpy(float)
    query = earth & ~service & ((fees[:, 1] < fees[:, 2]) == mall)
    bank = service & ((fees > 0).sum(1) >= 2)
    if ref is not None:
        bank &= ref
    a, b, c = parent.EARTH
    d, u, low, h, v, w, t = parent.counts(g, value, earth, [-a, a, -b, b, -c, c, 0], radius, bank)
    return query * (d + h - t - (v + w) / 2) / (1 + u + low)


def training_only(x, data, blocks, n):
    res = {}
    for tag, t, q, d, w in blocks:
        mask = np.zeros(len(x), bool)
        mask[t] = True
        z = food(x, data, ref=mask)
        b = z[t] @ d / (16 + z[t] ** 2 @ w)
        res.setdefault(tag, np.full(len(x), np.nan))[q] = z[q] * b
    return align(res, n), res["full"][n:]


def run():
    x, y, g, ids, refs, hard, blocks = load()
    n = len(y)
    data = parent.inputs(x, g)
    previous = signals(parent.design(data)[0], blocks, n, 16)

    def replace(peak):
        updated = parent.fit(mars_ratio.fields(data, peak=peak), blocks, n, 8)
        return combine(updated, previous, np.subtract)

    mars = replace(PEAK)
    field = food(x, data)
    earth = signals(field, blocks, n, 16)
    assert not np.any((field != 0) & data[3])
    main = combine(mars, earth, np.add)
    stats = evaluate(y, g, {k: refs[k] for k in PANELS}, hard, main)
    full = combine(main, parent.fit(parent.design(data), blocks, n), np.add)
    hist = score(y, refs, full)
    before, after = np.ones((2, n), bool)
    for key in PANELS:
        before &= (refs[key][:n] >= 0.5) != y
        after &= (odds(refs[key][:n]) + main[0][key] >= 0) != y
        row = stats[key]
        if key != "mixed":
            tag = "fresh" if key == "aligned" else key
            row["by_fold"] = [
                compare(y, refs[key], main[0][key], q)["net"] for k, _, q, _, _ in blocks if k == tag
            ]
            assert sum(row["by_fold"]) == row["net"]
        print(key, row["correct"], row["net"], row["log_gain"], row["orders"]["interval"])
    controls = {
        "mars_only": score(y, refs, mars),
        "food_only": score(y, refs, earth),
        "food_train_only": score(y, refs, training_only(x, data, blocks, n)),
        "shopping": score(y, refs, signals(food(x, data, mall=True), blocks, n, 16)),
    }
    for radius in (0.49, 0.51, 1.0):
        controls[f"food_{radius}"] = score(y, refs, signals(food(x, data, radius), blocks, n, 16))
    for peak in (parent.MARS, 0.09420):
        controls[f"both_{peak}"] = score(y, refs, combine(replace(peak), earth, np.add))
    active = (data[2] & data[3]) | (field != 0)
    result = dict(
        method="Replace the old Mars term by the two sign-specific terms at log gap 0.0936, penalty 8. For retail-majority Earth bills with food >= mall use cross-booking counts within 0.5 among service-majority bills with at least two charges, penalty 16.",
        limits="Local exploration only. Screened populations, shifts, origin-specific transformations and neighbor choices on reused labels. Historical control columns measure incremental changes alone on their original references.",
        full_recipe_vs_history={k: hist[k] for k in ("legacy", "alternate")},
        source=sha256(SOURCE),
        food_train=int((field[:n] != 0).sum()),
        food_test=int((field[n:] != 0).sum()),
        before=int(before.sum()),
        after=int(after.sum()),
        recovered=int((before & ~after).sum()),
        introduced=int((after & ~before).sum()),
        persistent_before=int(hard.sum()),
        persistent_after=int((hard & after).sum()),
        validation=stats,
        score_fields=["net", "log_gain"],
        controls=controls,
    )
    save("ratio_extension", ids, y, g, refs, active, main, result, keys=PANELS)
    print(result["test"], result["after"], result["persistent_after"], controls["food_train_only"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
