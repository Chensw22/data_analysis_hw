"""Pool cross-deck comparisons in the Mars charge distribution across neighbor counts."""

import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14.payer_pair import KEYS, parent, save
from experiments.local_d14.neighborhoods import permutations
from experiments.local_d14.roster_contrasts import (
    CACHE,
    FEES,
    align,
    profiles,
    sha256,
    score,
    evaluate,
    signals,
)

PARENT = CACHE / "neighborhoods.npz"
NEIGHBORS = np.arange(10, 101, 10)


def features(amount, deck, g, active, ref=None, scale=False):
    query = np.flatnonzero(active)
    bank = query if ref is None else query[ref[query]]
    grid = NEIGHBORS
    if scale:
        grid = np.rint(grid * len(bank) / len(query)).astype(int)
    z = np.zeros((len(grid), len(g)))
    for ix in np.array_split(query, 8):
        gap = np.abs(amount[ix, None] - amount[bank])
        gap[g[ix, None] == g[bank]] = np.inf
        boundary = np.partition(gap, grid - 1)[:, grid - 1]
        assert np.isfinite(boundary).all()
        same = deck[ix, None] == deck[bank]
        for j, limit in enumerate(boundary.T):
            use = gap <= limit[:, None]
            inside = (use & same).sum(1)
            outside = use.sum(1) - inside
            z[j, ix] = np.maximum(0, np.log((outside + 4) / (inside + 4)))
    return z


def training_only(total, deck, g, active, blocks, n, scale):
    result = {}
    for key, t, q, grad, w in blocks:
        ref = np.zeros(len(g), bool)
        ref[t] = True
        z = features(total, deck, g, active, ref, scale).mean(0)
        beta = (z[t] @ grad) / (16 + z[t] ** 2 @ w)
        result.setdefault(key, np.full(len(g), np.nan))[q] = beta * z[q]
    return align(result, n), result["full"][n:]


def run():
    x, y, g, ids, refs, common, blocks = parent(PARENT)
    n = len(y)
    cell = profiles(x, g)[0]
    deck = x.Deck.fillna("?").to_numpy()
    a = x[FEES].to_numpy(float)
    total = a.sum(1)
    valid = (deck != "?") & np.isfinite(total)
    active = (cell == 2) & valid
    hard = common.copy()
    for file in (PARENT, CACHE / "second_fares.npz"):
        with np.load(file) as z:
            np.testing.assert_array_equal(z["ids"], ids)
            hard &= np.all([(z[col][:n] >= 0.5) != y for col in ("chosen", "aligned", "third")], axis=0)
    assert hard.sum() == 809
    all_k = features(total, deck, g, active)
    z = all_k.mean(0)
    change = signals(z, blocks, n, 16)
    point = score(y, refs, change)
    share = np.zeros(len(x))
    share[active] = a[active][:, [0, 3, 4]].sum(1) / total[active]
    alternatives = dict(
        personal=z * (0.5 + share),
        retail=z * (1.5 - share),
        adjusted=features(total + 0.5 * (a > 0).sum(1), deck, g, active).mean(0),
        labeled=features(total, deck, g, active, np.arange(len(g)) < n).mean(0),
        europa=features(total, deck, g, valid & (cell == 3)).mean(0),
    )
    counts = (a > 0).sum(1)
    bucket = (
        1000 * np.unique(deck, return_inverse=True)[1]
        + 10 * np.minimum(np.nan_to_num(total) // 500, 10)
        + counts
    )
    report = dict(
        method="Complete Mars receipts with a recorded deck. Use the 10,20,...,100 closest raw totals across different bookings, retaining all ties at the boundary. Average positive log((other deck count+4)/(same deck count+4)). Fit one logit shift with penalty 16 on the outer training bookings' inner residuals.",
        limits="Reused labels. Neighbor counts, smoothing, other planets and service weighting were explored. Full unlabeled roster used in the main estimate. Permutations do not account for rule selection. Historical replay excludes 161 passengers. Alternate covers all 8,693.",
        parent_sha256=sha256(PARENT),
        score_fields=["net", "log_gain"],
        counts=dict(
            eligible_train=int(active[:n].sum()),
            train=int((z[:n] > 0).sum()),
            test=int((z[n:] > 0).sum()),
            common=int((hard & (z[:n] > 0)).sum()),
        ),
        validation=evaluate(y, g, refs, hard, change),
        by_size={
            str(k): score(y, refs, signals(v, blocks, n, 16)) for k, v in zip(NEIGHBORS, all_k, strict=True)
        },
        alternatives={k: score(y, refs, signals(v, blocks, n, 16)) for k, v in alternatives.items()},
        training_only={
            k: score(y, refs, training_only(total, deck, g, active, blocks, n, scale))
            for k, scale in (("fixed", False), ("scaled_to_bank", True))
        },
        control=dict(
            method="Shuffle the neighborhood feature within deck, 500-unit total bin capped at 10 and count of positive charges. Refit and count draws reaching the observed gain.",
            seed=20261226,
            repeats=999,
            counts=permutations(
                np.flatnonzero(active[:n]), bucket, z[None], y, g, refs, blocks, point, False
            ),
        ),
    )
    print(point, report["training_only"], report["control"]["counts"], report["counts"])
    for k in KEYS:
        row = report["validation"][k]
        print(k, row["correct"], row["accuracy"], row["orders"]["interval"], row["common"])
    save("mars_neighborhood", ids, y, g, refs, z, change, report)
    print(report["test"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
