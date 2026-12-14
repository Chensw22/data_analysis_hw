"""Select a destination contrast on the flanks of the two Mars bill peaks."""

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.local_d14 import adjacent_party, bill_ratios, mars_ratio, ratio_extension
from experiments.local_d14.child_gap import PANELS, save
from experiments.local_d14.roster_contrasts import (
    CACHE,
    align,
    combine,
    compare,
    evaluate,
    odds,
    score,
    sha256,
)

SOURCE = CACHE / "adjacent_party.npz"


def load():
    x, y, g, ids, refs, hard, blocks = adjacent_party.load()
    with np.load(SOURCE) as z:
        for k, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[k], v)
        for k in PANELS:
            refs[k] = z["chosen" if k == "mixed" else k]
            hard &= (refs[k][: len(y)] >= 0.5) != y
    assert hard.sum() == 660
    return x, y, g, ids, refs, hard, blocks


def library(data, routes, bank=None, radius=1.0, step=0.0078):
    g, value, service, mars, _ = data
    offsets = np.array([-bill_ratios.MARS, 0])[:, None] + step * np.array([-1, 0, 1])

    def count(use):
        return bill_ratios.counts(g, value, use, offsets.ravel(), radius, bank).reshape(2, 3, len(g))

    total = count(mars)
    same = sum(count(mars & (routes == route)) for route in np.unique(routes[mars]))
    assert np.all(same <= total)

    def contrast(a):
        return np.log1p(a[0]) - np.log1p(a[1])

    fields = {}
    for key, ix in (("sum", [0, 1, 2]), ("center", [1]), ("flank", [0, 2])):
        a = total[:, ix].sum(axis=1)
        b = same[:, ix].sum(axis=1)
        all_routes = contrast(a)
        match = contrast(b)
        other = contrast(a - b)
        fraction = (b + 1) / (a + 1)
        terms = dict(
            all=all_routes,
            match=match,
            half=match - 0.5 * all_routes,
            opposite=match - other,
            difference=match - all_routes,
            share=fraction[0] - fraction[1],
            other=other,
        )
        for mode, z in terms.items():
            fields[f"{key}_{mode}"] = z * service
    return fields


def fit(data, routes, y, blocks, *, training_only=False, without_test=False, refresh=True, **kw):
    g = data[0]
    n = len(y)
    available = np.arange(len(g)) < n
    if not training_only:
        fields = library(data, routes, available if without_test else None, **kw)
    # Refit the preceding split-slope term *inside* each training partition.
    previous = mars_ratio.fields(data, peak=ratio_extension.PEAK)
    panels = {}
    selection = []
    for key, t, q, d, w in blocks:
        assert not np.intersect1d(g[t], g[q]).size
        if training_only:
            fields = library(data, routes, np.isin(np.arange(len(g)), t), **kw)
        if refresh:
            base = mars_ratio.estimate(previous, t, d, w)
            p = expit(odds(y[t] - d) + base @ previous[:, t])
            d, w = y[t] - p, p * (1 - p)
        z = np.asarray(list(fields.values()))
        a = z[:, t]
        grad = a @ d
        info = a**2 @ w
        coef = grad / (16 + info)
        evidence = 0.5 * (coef * grad - np.log1p(info / 16))
        j = int(evidence.argmax())
        panels.setdefault(key, np.full(len(g), np.nan))[q] = coef[j] * z[j, q]
        selection.append(dict(panel=key, rule=list(fields)[j], slope=round(float(coef[j]), 6)))
    return (align(panels, n), panels["full"][n:]), selection


def run():
    x, y, g, ids, refs, hard, blocks = load()
    n = len(y)
    data = bill_ratios.inputs(x, g)
    routes = x.Destination.fillna("?").to_numpy()
    main, selection = fit(data, routes, y, blocks)
    target = data[2] & data[3]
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
        print(k, stats[k]["correct"], stats[k]["accuracy"], stats[k]["orders"]["interval"])

    def check(**kw):
        return score(y, refs, fit(data, routes, y, blocks, **kw)[0])

    controls = dict(
        training_only=check(training_only=True),
        without_test=check(without_test=True),
        raw_residual=check(refresh=False),
        narrow=check(radius=0.5),
        wide=check(radius=1.5),
        step_low=check(step=0.0077),
        step_high=check(step=0.0079),
    )
    prior = bill_ratios.fit(mars_ratio.fields(data, peak=ratio_extension.PEAK), blocks, n, mars_ratio.PENALTY)
    legacy = refs["legacy"][n:]
    history = {k: refs[k] for k in ("legacy", "alternate")}
    transfer = {}
    for label, pair in (("new_only", main), ("previous", prior), ("both", combine(prior, main, np.add))):
        transfer[label] = dict(
            scores={k: score(y, refs, pair)[k] for k in history},
            changes=int(np.sum((odds(legacy) + pair[1] >= 0) != (legacy >= 0.5))),
        )
    result = dict(
        method="Mars, complete bills with a personal-service majority. Compare log1p counts from different bookings around 0 and -0.09390 on the log scale. Center and/or flanks at ±0.0078, radius 1. Seven ways to compare same-destination counts with all or other counts. Unknown destination is its own category. Fit the earlier -0.09360 split correction on inner residuals first. Select one of 21 terms by approximate marginal log likelihood in each training fold with penalty 16.",
        limits="Exploratory. Over 900 related price, destination and deck contrasts screened with reused labels before defining this family. The selection step covers only the final 21 rules. Intervals do not cover prior screening. Controls restricting the reference bank change the new feature only. The historical base lacks the preceding Mars correction.",
        source=sha256(SOURCE),
        selection=selection,
        score_fields=["net", "log_gain"],
        before=int(before.sum()),
        after=int(after.sum()),
        recovered=int((before & ~after).sum()),
        introduced=int((after & ~before).sum()),
        persistent_before=int(hard.sum()),
        persistent_after=int((hard & after).sum()),
        eligible_train=int(target[:n].sum()),
        eligible_test=int(target[n:].sum()),
        test_changes=int(np.sum((odds(refs["mixed"][n:]) + main[1] >= 0) != (refs["mixed"][n:] >= 0.5))),
        historical=transfer,
        controls=controls,
        validation=stats,
    )
    save("mars_destination", ids, y, g, refs, target, main, result, keys=PANELS)
    print(result["test"], result["after"], result["persistent_after"], result["test_changes"])
    print(controls["training_only"], controls["without_test"], transfer)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
