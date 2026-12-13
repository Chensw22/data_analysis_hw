"""Same age band among similar bills from other bookings, with shuffled-neighbor controls."""

import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14.companion_sleep import (
    CACHE,
    PANELS,
    PENALTY,
    baseline,
    assess,
    signals,
    score,
    sha256,
    shuffle_counts,
    save,
    profiles,
)
from experiments.local_d14.roster_contrasts import align, budgets

PARENT = CACHE / "companion_sleep.npz"
RADII = (1.0, 1.5, 2.0)


def load():
    x, y, g, ids, refs, hard, blocks = baseline()
    with np.load(PARENT) as z:
        for k, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[k], v)
        for k in PANELS:
            p = z["chosen" if k == "mixed" else k]
            refs[k] = p
            hard &= (p[: len(y)] >= 0.5) != y
    assert hard.sum() == 793
    return x, y, g, ids, refs, hard, blocks


def neighbors(eligible, age, g, amount, ref=None, bounds=(18, 25), radii=RADII):
    pool = np.flatnonzero(eligible if ref is None else eligible & ref)
    pool = pool[np.argsort(amount[pool])]
    q = np.flatnonzero(eligible & (age <= bounds[-1]))
    band = np.searchsorted(bounds, age)
    rate = np.bincount(band[pool], minlength=len(bounds) + 1)[band[q]] / len(pool)
    assert np.all((rate > 0) & (rate < 1))
    edges = []
    for r in radii:
        low = np.searchsorted(amount[pool], amount[q] - r)
        high = np.searchsorted(amount[pool], amount[q] + r, side="right")
        repeats = high - low
        i = np.repeat(np.arange(len(q)), repeats)
        j = pool[np.arange(len(i)) + np.repeat(low - np.r_[0, np.cumsum(repeats)[:-1]], repeats)]
        valid = g[q[i]] != g[j]
        i, j = i[valid], j[valid]
        edges.append((i, j, np.bincount(i, minlength=len(q))))
    return q, band, rate, edges


def contrast(data, neighbor_band=None):
    q, band, rate, edges = data
    if neighbor_band is None:
        neighbor_band = band
    output = np.zeros(len(q))
    for i, j, total in edges:
        same = np.bincount(i[band[q[i]] == neighbor_band[j]], minlength=len(q))
        inc = np.log1p(same / (4 * rate)) - np.log1p((total - same) / (4 * (1 - rate)))
        output += np.maximum(inc, 0)
    z = np.zeros(len(band))
    z[q] = output / len(edges)
    return z


def restricted(inputs, blocks, n):
    panels = {}
    for key, t, q, d, w in blocks:
        ref = np.zeros(len(inputs[0]), bool)
        ref[t] = True
        z = contrast(neighbors(*inputs, ref=ref))
        beta = (z[t] @ d) / (PENALTY + (z[t] ** 2) @ w)
        panels.setdefault(key, np.full(len(z), np.nan))[q] = z[q] * beta
    return align(panels, n), panels["full"][n:]


def shuffle(data, eligible, strata, g, y, refs, blocks, observed, repeats=999, seed=20261229):
    q, band, _, _ = data
    ix = q[q < len(y)]
    bank = np.flatnonzero(eligible)
    order = bank[np.argsort(strata[bank], kind="stable")]
    groups = np.split(order, 1 + np.flatnonzero(np.diff(strata[order])))
    rng = np.random.default_rng(seed)
    assignments = np.tile(band.astype(np.int8), (repeats + 1, 1))
    for cols in groups:
        if np.unique(band[cols]).size > 1:
            assignments[1:, cols] = rng.permuted(assignments[1:, cols], axis=1)
    design = np.stack([contrast(data, v)[ix] for v in assignments])
    return shuffle_counts(ix, design, g, y, refs, blocks, observed, seed)


def run():
    x, y, g, ids, refs, hard, blocks = load()
    n = len(y)
    cell = profiles(x, g)[0]
    age = x.Age.to_numpy(float)
    total, count, _, _ = budgets(x, g, cell)
    amount = total + 0.5 * count
    eligible = (cell < 2) & np.isfinite(amount) & np.isfinite(age)
    inputs = (eligible, age, g, amount)
    data = neighbors(*inputs)
    z = contrast(data)
    full, validation, remaining, fit = assess(z, g, y, refs, hard, blocks)
    controls = dict(
        target_only=eligible & (age <= 25),
        raw=contrast(neighbors(eligible, age, g, total)),
        wider=contrast(neighbors(*inputs, radii=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0))),
    )
    for a, b in [(17, 25), (19, 25), (18, 24), (18, 26)]:
        controls[f"ages_{a}_{b}"] = contrast(neighbors(*inputs, bounds=(a, b)))
    deck = np.unique(x.Deck.fillna("?").to_numpy(), return_inverse=True)[1]
    bins = np.nan_to_num(amount // 100).astype(int)
    strata = np.unique(np.c_[deck, bins, count], axis=0, return_inverse=True)[1]
    report = dict(
        method="Earth payer with complete bill and age. Compare age bands up to 18, 19 to 25, and older, scoring the first two. Add half the positive service count to the total. At distances up to 1, 1.5 and 2, exclude the entire booking. Take the mean positive log odds excess of own age band with four prior observations at the roster rate. Fit inner residual coefficients with penalty 16.",
        limits="Local development after comparing historical price shifts, demographic matching, service groups, age limits, amounts and distances. No external fares in this feature. The main result uses the unlabeled roster. The shuffle changes only neighbor ages within deck, 100-unit adjusted bill bin and number of positive charges. It does not adjust for model selection.",
        parent_sha256=sha256(PARENT),
        coefficients=fit,
        rows=dict(
            eligible=int(np.sum(data[0] < n)),
            nonzero=int(np.count_nonzero(z[:n])),
            test_nonzero=int(np.count_nonzero(z[n:])),
            prior_errors=int(hard.sum()),
            covered=int(np.sum(hard & (z[:n] != 0))),
            still_wrong=int(remaining.sum()),
        ),
        validation=validation,
        score_fields=["net", "log_gain"],
        training_only=score(y, refs, restricted(inputs, blocks, n)),
        controls={k: score(y, refs, signals(v, blocks, n, PENALTY)) for k, v in controls.items()},
        sensitivity={str(p): score(y, refs, signals(z, blocks, n, p)) for p in (8, 12, 20, 32)},
        shuffle=shuffle(data, eligible, strata, g, y, refs, blocks, score(y, refs, full)),
    )
    save("fare_peers", ids, y, g, refs, z, full, report, keys=PANELS)
    for k, row in validation.items():
        print(k, row.get("correct"), row["net"], row["log_gain"], row.get("by_fold"))
    print(report["rows"], report["shuffle"], report["test"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
