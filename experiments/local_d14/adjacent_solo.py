"""Immediate cabin neighbors for adult Earth solo travelers with no recorded spending."""

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.local_d14 import sleep_receipts as parent
from experiments.local_d14.child_gap import PANELS, save
from experiments.local_d14.ratio_extension import training_only
from experiments.local_d14.roster_contrasts import (
    CACHE,
    compare,
    evaluate,
    odds,
    profiles,
    score,
    sha256,
    signals,
)

SOURCE = CACHE / "sleep_receipts.npz"


def load():
    x, y, g, ids, refs, hard, blocks = parent.load()
    with np.load(SOURCE) as z:
        for k, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[k], v)
        for k in PANELS:
            refs[k] = z["chosen" if k == "mixed" else k]
            hard &= (refs[k][: len(y)] >= 0.5) != y
    assert hard.sum() == 680
    return x, y, g, ids, refs, hard, blocks


def field(x, g, side="P", gap=1, min_age=18, bank=None, adult_bank=False):
    pos = x.CabinNumber.to_numpy(float)
    age = x.Age.to_numpy(float)
    cell = profiles(x, g)[0]
    group = (cell == 4) & (np.bincount(g)[g] == 1) & np.isfinite(pos)
    group &= (x.Deck.eq("G") & x.Side.eq(side)).fillna(False).to_numpy(bool)
    use = group.copy() if min_age is None else group & (age >= min_age)
    donors = use.copy() if adult_bank else group.copy()
    if bank is not None:
        donors &= bank
    query = pos[use]
    ref = pos[donors]
    assert gap > 0 and len(np.unique(ref)) == len(ref)
    z = np.zeros(len(g))
    z[use] = 1.0 - np.isin(query - gap, ref) - np.isin(query + gap, ref)
    return z, use


def run():
    x, y, g, ids, refs, hard, blocks = load()
    n = len(y)
    z, use = field(x, g)
    main = signals(z, blocks, n, 16)
    stats = evaluate(y, g, refs, hard, main)
    before, after = np.ones((2, n), bool)
    for k in PANELS:
        before &= (refs[k][:n] >= 0.5) != y
        after &= (odds(refs[k][:n]) + main[0][k] >= 0) != y
        if k != "mixed":
            tag = "fresh" if k == "aligned" else k
            folds = [compare(y, refs[k], main[0][k], q)["net"] for key, _, q, _, _ in blocks if key == tag]
            assert sum(folds) == stats[k]["net"]
            stats[k]["by_fold"] = folds
        print(k, stats[k]["correct"], stats[k]["accuracy"], stats[k]["orders"]["interval"])

    def check(**options):
        v, _ = field(x, g, **options)
        return score(y, refs, signals(v, blocks, n, 16))

    controls = dict(
        any_age=check(min_age=None),
        age13=check(min_age=13),
        adult_neighbors=check(adult_bank=True),
        starboard=check(side="S"),
        without_test=check(bank=np.arange(len(g)) < n),
        training_only=score(y, refs, training_only(len(g), lambda t: field(x, g, bank=t)[0], blocks, n)),
    )
    for d in range(2, 8):
        controls[f"gap_{d}"] = check(gap=d)
    for penalty in [8, 32]:
        controls[f"penalty_{penalty}"] = score(y, refs, signals(z, blocks, n, penalty))
    groups = {}
    for count in (0, 1, 2):
        i = np.flatnonzero((use & (z == 1 - count))[:n])
        groups[str(count)] = dict(
            rows=len(i),
            test=int((use & (z == 1 - count))[n:].sum()),
            positive=int(y[i].sum()),
            expected=float(np.mean([refs[k][i].sum() for k in PANELS])),
        )
    pos = x.CabinNumber.to_numpy(float)
    quarters = {}
    for lo in range(0, int(pos[use].max()) + 1, 400):
        i = np.flatnonzero((use & (pos >= lo) & (pos < lo + 400))[:n])
        quarters[str(lo)] = {k: compare(y, refs[k], main[0][k], i)["net"] for k in PANELS}
    legacy = refs["legacy"][n:]
    result = dict(
        method="G port, Earth cell 4, single passenger. For adults aged 18+ subtract the number of adjacent cabin numbers occupied by that group of any age from one. All manifest covariates. Fit one slope on inner booking-held residuals with penalty 16.",
        limits="Exploratory. Side, solo definition and adjacency were screened. Ages 13 and 18 were tried after seeing the effect by age. Reused labels across panels and checks. Omitting test rows leaves genuine gaps in the manifest. Not independent validation.",
        source=sha256(SOURCE),
        groups_by_neighbor_count=groups,
        net_by_cabin_range_start=quarters,
        full_slope=float(main[1][z[n:] == 1].mean()),
        legacy_test_changes=int(np.sum((odds(legacy) + main[1] >= 0) != (legacy >= 0.5))),
        before=int(before.sum()),
        after=int(after.sum()),
        recovered=int((before & ~after).sum()),
        introduced=int((after & ~before).sum()),
        persistent_before=int(hard.sum()),
        persistent_after=int((hard & after).sum()),
        validation=stats,
        controls=controls,
        score_fields=["net", "log_gain"],
    )
    save("adjacent_solo", ids, y, g, refs, z, main, result, keys=PANELS)
    print(
        result["test"],
        result["after"],
        result["persistent_after"],
        controls["without_test"],
        controls["training_only"],
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
