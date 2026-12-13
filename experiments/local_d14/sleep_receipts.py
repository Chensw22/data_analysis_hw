"""Incomplete bills and retail share among companions of sleeping Earth passengers."""

import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import ratio_extension as parent
from experiments.local_d14.child_gap import PANELS, save
from experiments.local_d14.roster_contrasts import (
    CACHE,
    FEES,
    compare,
    evaluate,
    odds,
    profiles,
    score,
    sha256,
    signals,
)
from experiments.local_d14 import bill_ratios

SOURCES = [CACHE / (tag + ".npz") for tag in ("ratio_extension", "outer_peak")]


def load():
    x, y, g, ids, refs, hard, blocks = parent.load()
    for path, count in zip(SOURCES, (685, 683), strict=True):
        with np.load(path) as z:
            for k, v in dict(ids=ids, y=y, group=g).items():
                np.testing.assert_array_equal(z[k], v)
            for k in PANELS:
                refs[k] = z["chosen" if k == "mixed" else k]
                hard &= (refs[k][: len(y)] >= 0.5) != y
        assert hard.sum() == count
    return x, y, g, ids, refs, hard, blocks


def fields(x, g):
    cell = profiles(x, g)[0]
    asleep = x.CryoSleep.eq("True").fillna(False).to_numpy(bool)
    eligible = (cell == 4) & asleep
    pay = cell < 2
    _, value, service, _, complete = bill_ratios.inputs(x, g)
    retail = complete & ~service
    assert not (eligible & pay).any()

    def total(a):
        return np.bincount(g, weights=a)[g]

    den = np.maximum(total(complete), 1.0)
    share = eligible * total(retail) / den
    missing = eligible & (total(pay) > 0) & (total(complete) == 0)
    assert not np.any(share[missing])
    fraction = share - missing

    # Earlier comparison with external-order neighbors, computed only from each training set.
    bank = service & complete & ((x[FEES].to_numpy(float) > 0).sum(1) >= 2)
    a, b, c = bill_ratios.EARTH

    def density(t):
        count = bill_ratios.counts(g, value, complete, [0, -a, a, -b, b, -c, c], 1.0, t & bank).sum(0)
        return eligible * total(retail * np.log1p(count)) / den

    return (
        fraction,
        dict(
            share=share,
            missing=missing,
            flag=(share > 0).astype(float) - missing,
            no_payers_too=share - (eligible & (total(complete) == 0) & (np.bincount(g)[g] > 1)),
        ),
        density,
    )


def run():
    x, y, g, ids, refs, hard, blocks = load()
    n = len(y)
    z, controls, density = fields(x, g)
    main = signals(z, blocks, n, 16)
    stats = evaluate(y, g, refs, hard, main)
    for key, row in stats.items():
        if key == "mixed":
            continue
        tag = {"aligned": "fresh", "legacy": "fold", "alternate": "alt"}.get(key, key)
        row["by_fold"] = [
            compare(y, refs[key], main[0][key], q)["net"] for name, _, q, _, _ in blocks if name == tag
        ]
        assert sum(row["by_fold"]) == row["net"]
    before, after = np.ones((2, n), bool)
    for key in PANELS:
        before &= (refs[key][:n] >= 0.5) != y
        after &= (odds(refs[key][:n]) + main[0][key] >= 0) != y
        print(key, stats[key]["correct"], stats[key]["net"], stats[key]["log_gain"])
    controls = {name: score(y, refs, signals(f, blocks, n, 16)) for name, f in controls.items()}
    controls["density"] = score(y, refs, parent.training_only(len(g), density, blocks, n))
    for pen in (8, 32):
        controls["penalty_" + str(pen)] = score(y, refs, signals(z, blocks, n, pen))
    use = z[n:] != 0
    legacy = refs["legacy"][n:]
    evidence = {}
    for label, mask in (("retail_present", z > 0), ("only_incomplete", z < 0)):
        idx = np.flatnonzero(mask[:n])
        evidence[label] = dict(
            rows=len(idx),
            orders=int(np.unique(g[idx]).size),
            test=int(mask[n:].sum()),
            positive=int(y[idx].sum()),
            expected=float(np.sum(refs["aligned"][idx])),
            change={k: compare(y, refs[k], main[0][k], idx)["net"] for k in PANELS},
        )
    result = dict(
        method="In the Earth no-positive-charge group, use passengers recorded as asleep. Feature is the retail-majority fraction among complete paying Earth companions. Use -1 when paying companions exist but none has a complete bill, and 0 for no paying companions. Fit one coefficient to inner booking-held residuals, penalty 16.",
        limits="Exploratory choices of population, fee completeness, companion count, density and sign. Six panels reuse labels. Incomplete-only group has few independent orders.",
        sources=[sha256(p) for p in SOURCES],
        groups=evidence,
        full_slope=float(np.mean(main[1][use] / z[n:][use])),
        before=int(before.sum()),
        after=int(after.sum()),
        recovered=int((before & ~after).sum()),
        introduced=int((after & ~before).sum()),
        persistent_before=int(hard.sum()),
        persistent_after=int((hard & after).sum()),
        legacy_test_changes=int(np.sum((odds(legacy) + main[1] >= 0) != (legacy >= 0.5))),
        validation=stats,
        controls=controls,
        score_fields=["net", "log_gain"],
    )
    save("sleep_receipts", ids, y, g, refs, z, main, result, keys=PANELS)
    print(result["test"], result["after"], result["persistent_after"], evidence)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
