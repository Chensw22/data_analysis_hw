"""Age gaps to sleeping children on the same booking. Local development only."""

import argparse
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import booking3, earth_residuals, trappist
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
from experiments.local_d14.payer_pair import save

SOURCE = CACHE / "trappist.npz"
MACRO = booking3.output_dir(False, False, macro=True) / "comparison.npz"
PANELS = (*trappist.PANELS, "macro")


def load(include_macro=True):
    x, y, g, ids, refs, hard, blocks = trappist.load()
    n = len(y)
    with np.load(SOURCE) as z:
        for k, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[k], v)
        for k in trappist.PANELS:
            refs[k] = z["chosen" if k == "mixed" else k]
            hard &= (refs[k][:n] >= 0.5) != y
    assert hard.sum() == 725
    if include_macro:
        with np.load(MACRO) as z:
            for k, v in dict(
                ids=ids[:n], y=y, group=g[:n], fold=booking3.partition(g, n, macro=True)
            ).items():
                np.testing.assert_array_equal(z[k], v)
            refs["macro"] = np.r_[z["trappist"], refs["mixed"][n:]]
            for i in range(3):
                t, q = booking3.split(g, n, i, macro=True)
                p = z[f"inner{i}"]
                assert p.shape == t.shape and np.all((p > 0) & (p < 1))
                blocks.append(("macro", t, q, y[t] - p, p * (1 - p)))
            hard &= (refs["macro"][:n] >= 0.5) != y
    return x, y, g, ids, refs, hard, blocks


def fields(x, g, cell):
    age = x.Age.to_numpy(float)
    child = (cell == 4) & (age < 13)
    asleep = x.CryoSleep.eq("True").fillna(False).to_numpy(bool)
    rows = np.flatnonzero(child & (np.bincount(g)[g] > 1))
    size = np.bincount(g)
    i = np.repeat(rows, size[g[rows]])
    offset = np.arange(len(i)) - np.repeat(np.cumsum(size[g[rows]]) - size[g[rows]], size[g[rows]])
    j = np.argsort(g, kind="stable")[(np.cumsum(size) - size)[g[i]] + offset]
    keep = (i != j) & child[j]
    i, j = i[keep], j[keep]
    np.testing.assert_array_equal(g[i], g[j])

    def total(w):
        return np.bincount(i, weights=w, minlength=len(g))

    gap = np.abs(age[i] - age[j]) / 5
    return total(gap * asleep[j]), dict(
        count=total(asleep[j]),
        all_children=total(gap),
        average=total(gap * asleep[j]) / np.maximum(1, np.bincount(i, minlength=len(g))),
    )


def refresh(x, y, g, ids, cell, blocks):
    # Refit the five preceding terms and then the two-zero-spenders term within each training set.
    earlier = earth_residuals.recalibrate(x, g, ids, cell, y, blocks)
    pair = earth_residuals.populations(x, g, cell)[0][0]
    updated = []
    for k, t, q, d, w in earlier:
        z = pair[t]
        slope = (z @ d) / (16 + z @ w)
        p = expit(odds(y[t] - d) + z * slope)
        updated.append((k, t, q, y[t] - p, p * (1 - p)))
    return updated


def run(include_macro):
    x, y, g, ids, refs, hard, blocks = load(include_macro)
    n = len(y)
    cell = profiles(x, g)[0]
    z, controls = fields(x, g, cell)
    updated = refresh(x, y, g, ids, cell, blocks)
    main = signals(z, updated, n, 16)
    stats = evaluate(y, g, refs, hard, main)
    panels = PANELS if include_macro else trappist.PANELS
    before = np.ones(n, bool)
    after = before.copy()
    for k in panels:
        before &= (refs[k][:n] >= 0.5) != y
        after &= (odds(refs[k][:n]) + main[0][k] >= 0) != y
        if k != "mixed":
            tag = "fresh" if k == "aligned" else k
            by_fold = [
                compare(y, refs[k], main[0][k], q)["net"] for name, _, q, _, _ in blocks if name == tag
            ]
            assert sum(by_fold) == stats[k]["net"]
            stats[k]["by_fold"] = by_fold
        print(k, stats[k]["net"], stats[k]["log_gain"], stats[k].get("by_fold"))
    alternatives = {k: score(y, refs, signals(v, updated, n, 16)) for k, v in controls.items()}
    alternatives["raw_tree"] = score(y, refs, signals(z, blocks, n, 16))
    for pen in (8, 32):
        alternatives[str(pen)] = score(y, refs, signals(z, updated, n, pen))
    locations = z[n:] > 0
    result = dict(
        method="Earth routing, no positive spending and age below 13. Sum absolute age gaps to sleeping children in the same group, in units of five years. Estimate one coefficient from updated training-order residuals. Penalty 16.",
        limits="Exploratory screening of companion age, sleep, sequence, scaling and count interactions. Same labeled passengers in every partition. The 128-order comparison was added after training started, before scoring. Orders need not be families.",
        train=int((z[:n] > 0).sum()),
        test_active=int(locations.sum()),
        slope=float(np.mean(main[1][locations] / z[n:][locations])),
        sources=[sha256(SOURCE)] + ([sha256(MACRO)] if include_macro else []),
        before=int(before.sum()),
        after=int(after.sum()),
        persistent_before=int(hard.sum()),
        persistent_after=int((hard & after).sum()),
        score_fields=["net", "log_gain"],
        controls=alternatives,
        validation=stats,
    )
    if include_macro:
        save("child_gap", ids, y, g, refs, z, main, result, keys=panels)
        print(result["test"], result["after"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-only", action="store_true")
    with threadpool_limits(1):
        run(not parser.parse_args().previous_only)
