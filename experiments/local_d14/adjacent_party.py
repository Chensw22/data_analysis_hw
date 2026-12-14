"""Compare occupancy one and two G-deck cabin numbers from a party."""

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.local_d14 import adjacent_solo as parent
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

SOURCE = CACHE / "adjacent_solo.npz"


def load():
    x, y, g, ids, refs, hard, blocks = parent.load()
    with np.load(SOURCE) as z:
        for k, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[k], v)
        for k in PANELS:
            refs[k] = z["chosen" if k == "mixed" else k]
            hard &= (refs[k][: len(y)] >= 0.5) != y
    assert hard.sum() == 665
    return x, y, g, ids, refs, hard, blocks


def field(x, g, bank=None, near=1, minimum=13):
    lane = x.Deck.eq("G").fillna(False).to_numpy(bool)
    multi = lane & (np.bincount(g)[g] > 1)
    use = multi & (profiles(x, g)[0] == 4) & (x.Age.to_numpy(float) >= minimum)
    pool = multi if bank is None else multi & bank
    pos = x.CabinNumber.to_numpy(float)
    side = x.Side.fillna("?").to_numpy()
    assert np.isfinite(pos[multi]).all() and np.isin(side[multi], ["P", "S"]).all()
    z = np.zeros(len(g))
    for s in ("P", "S"):
        j = np.flatnonzero(pool & (side == s))
        # Each recorded G cabin on one side belongs to just one booking.
        p = pos[j].astype(int)
        assert len(np.unique(np.c_[p, g[j]], axis=0)) == len(np.unique(p))
        offset = near + 1
        size = np.bincount(p + offset, minlength=int(pos[lane].max()) + 2 * offset + 1)
        value = (size >= 2).astype(float) - (size == 1)
        i = np.flatnonzero(use & (side == s))
        q = pos[i].astype(int) + offset
        z[i] = value[q - offset] + value[q + offset] - value[q - near] - value[q + near]
    return z


def run():
    x, y, g, ids, refs, hard, blocks = load()
    n = len(y)
    z = field(x, g)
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

    def check(feature, penalty=16):
        return score(y, refs, signals(feature, blocks, n, penalty))

    controls = dict(
        all_ages=check(field(x, g, minimum=0)),
        age18=check(field(x, g, minimum=18)),
        without_test=check(field(x, g, bank=np.arange(len(g)) < n)),
        training_only=score(y, refs, training_only(len(g), lambda t: field(x, g, bank=t), blocks, n)),
    )
    for d in range(2, 9):
        controls[f"near_{d}"] = check(field(x, g, near=d))
    for penalty in [8, 32]:
        controls[f"penalty_{penalty}"] = check(z, penalty)
    pos = x.CabinNumber.to_numpy(float)
    quarters = {}
    for lo in range(0, int(pos[z != 0].max()) + 1, 400):
        i = np.flatnonzero(((z != 0) & (pos >= lo) & (pos < lo + 400))[:n])
        quarters[str(lo)] = {k: compare(y, refs[k], main[0][k], i)["net"] for k in PANELS}
    legacy = refs["legacy"][n:]
    result = dict(
        method="Earth G party passengers aged 13+ with no positive spending. At each neighboring cabin on the same side, count recorded G occupants from multi-passenger orders. Code 2+ as 1, one as -1, otherwise zero. Sum at distance two minus sum at one. Fit one slope on inner residuals with penalty 16.",
        limits="Exploratory. Roughly 300 related neighbor features screened with the same labels. Full unlabeled manifest used. Last two splits reuse passengers. Intervals do not cover feature selection.",
        source=sha256(SOURCE),
        net_by_cabin_range_start=quarters,
        rows=int((z[:n] != 0).sum()),
        orders=len(np.unique(g[:n][z[:n] != 0])),
        test_rows=int((z[n:] != 0).sum()),
        test_orders=len(np.unique(g[n:][z[n:] != 0])),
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
    save("adjacent_party", ids, y, g, refs, z, main, result, keys=PANELS)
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
