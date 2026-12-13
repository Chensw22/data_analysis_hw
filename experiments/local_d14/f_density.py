"""Estimate the effect of nearby F-deck occupancy on solo Earth payers."""

import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14.fare_peers import (
    CACHE,
    PANELS,
    PENALTY,
    load as previous,
    profiles,
    sha256,
    signals,
    score,
    save,
)
from experiments.local_d14.companion_sleep import compare, odds, evaluate, paired, WIDTH
from experiments.local_d14.neighborhoods import choose, RADII, align

SOURCE = CACHE / "fare_peers.npz"
LIMIT = 15


def load():
    x, y, g, ids, refs, hard, blocks = previous()
    with np.load(SOURCE) as z:
        for k, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[k], v)
        for k in PANELS:
            p = z["chosen" if k == "mixed" else k]
            hard &= (p[: len(y)] >= 0.5) != y
            refs[k] = p
    assert hard.sum() == 792
    return x, y, g, ids, refs, hard, blocks


def density(pos, side, target, pool):
    # All target bookings consist of the query alone.
    z = np.zeros((len(RADII), len(pos)))
    for s in ("P", "S"):
        q = np.flatnonzero(target & (side == s))
        lane = np.sort(pos[pool & (side == s)])
        lo = np.searchsorted(lane, pos[q] - RADII[:, None])
        hi = np.searchsorted(lane, pos[q] + RADII[:, None], side="right")
        z[:, q] = (hi - lo) - pool[q]
    values = z[:, target]
    z[:, target] = (values - values.mean(1, keepdims=True)) / values.std(1, keepdims=True)
    return np.clip(z, -2, 2)


def fit(fields, blocks, n, penalty=PENALTY, restrict=None):
    rows, selected = {}, {}
    for key, t, q, d, w in blocks:
        a = fields if restrict is None else restrict(t)
        shift, r = choose(a[None], t, q, d, w, penalty)
        rows.setdefault(key, np.full(a.shape[1], np.nan))[q] = shift[0]
        selected.setdefault(key, []).append(int(r[0]))
    return (align(rows, n), rows["full"][n:]), selected


def rotate(ix, side, pos, z, y, refs, blocks, expected):
    # Rotate the full vector of neighboring counts along each side to
    # maintain spatial dependence. Re-select the radius after each rotation.
    inv = np.full(len(pos), -1)
    inv[ix] = np.arange(len(ix))
    active = []
    for key, t, q, d, w in blocks:
        if key in ("fresh", "alt", "third", "block"):
            keep = inv[t] >= 0
            active.append((key, inv[t[keep]], inv[q][inv[q] >= 0], d[keep], w[keep]))
    seed = 20261230
    rng = np.random.default_rng(seed)
    order = np.tile(np.arange(len(ix)), (1000, 1))
    for s in ("P", "S"):
        j = np.flatnonzero(side[ix] == s)
        j = j[np.argsort(pos[ix[j]])]
        offsets = rng.integers(len(j), size=(len(order) - 1, 1))
        order[1:, j] = j[(np.arange(len(j)) + offsets) % len(j)]
    outcomes = {k: [] for k in PANELS}
    for sample in np.array_split(order, 40):
        v = z[:, ix][:, sample].transpose(1, 0, 2)
        pred = {}
        for key, t, q, d, w in active:
            pred.setdefault(key, np.full(sample.shape, np.nan))[:, q] = choose(v, t, q, d, w, PENALTY)[0]
        for k, delta in dict(
            mixed=(pred["fresh"] + pred["alt"]) * 0.5,
            aligned=pred["fresh"],
            third=pred["third"],
            block=pred["block"],
        ).items():
            a = odds(refs[k][ix])
            b = a + delta
            net = ((b >= 0) == y[ix]).sum(1) - ((a >= 0) == y[ix]).sum()
            ll = (np.logaddexp(0, a) - np.logaddexp(0, b) + delta * y[ix]).sum(1)
            outcomes[k].append(np.c_[net, ll.round(3)])
    hits = {}
    for k, rows in outcomes.items():
        arr = np.vstack(rows)
        np.testing.assert_array_equal(arr[0], expected[k])
        hits[k] = arr[1:] >= arr[0]
    hits["all_four"] = np.logical_and.reduce(list(hits.values()))
    return dict(
        seed=seed, repeats=len(order) - 1, at_least_observed={k: h.sum(0).tolist() for k, h in hits.items()}
    )


def run():
    x, y, g, ids, refs, hard, blocks = load()
    n = len(y)
    cell = profiles(x, g)[0]
    target = (cell == 0) & (np.bincount(g)[g] == 1)
    lane = x.Deck.eq("F").fillna(False).to_numpy(bool)
    side = x.Side.fillna("?").to_numpy()
    pos = x.CabinNumber.to_numpy(float)
    assert np.all(np.isfinite(pos[lane]) & np.isin(side[lane], ("P", "S")))
    ix = np.flatnonzero(target[:n])
    inputs = pos, side, target
    full = density(*inputs, lane)
    z = full[:LIMIT]
    main, selected = fit(z, blocks, n)
    result = evaluate(y, g, refs, hard, main)
    for k, tag in [("aligned", "fresh"), ("third", "third"), ("block", "block")]:
        row = result[k]
        row["by_fold"] = [
            compare(y, refs[k], main[0][k], q)["net"] for key, _, q, _, _ in blocks if tag == key
        ]
        assert sum(row["by_fold"]) == row["net"]
    result["block"]["block_interval"] = paired((g[:n] - 1) // WIDTH, y, refs["block"][:n], main[0]["block"])[
        "interval"
    ]
    still = hard.copy()
    for k in PANELS:
        still &= (odds(refs[k][:n]) + main[0][k] >= 0) != y

    def training(t):
        pool = np.zeros(len(ids), bool)
        pool[t] = lane[t]
        return density(*inputs, pool)[:LIMIT]

    restricted, rr = fit(z, blocks, n, restrict=training)
    controls = dict(
        training_only=restricted,
        labeled_only=fit(density(*inputs, lane & (np.arange(len(ids)) < n))[:LIMIT], blocks, n)[0],
        extended=fit(full, blocks, n)[0],
    )
    for r in (1, 2, 3, 4, 5, 6):
        controls[f"fixed_{r}"] = signals(z[r - 1], blocks, n, PENALTY)
    for p in (8, 24, 32):
        controls[f"penalty_{p}"] = fit(z, blocks, n, p)[0]
    report = dict(
        method="Count other F passengers on the same side within each of 1 to 15 cabin numbers. Standardize within the full unlabeled set of solo Earth payers on F and clip to +/-2. Per training split select the largest squared inner residual gradient over penalized curvature with penalty 16.",
        limits="Exploratory choice of population, occupancy measure and maximum radius after comparing several. Counts include all unlabeled passengers. Restricted controls retain normalization over the same targets. Rotations by side refit radius and slope but do not cover the earlier feature search. Same labels across comparisons. Historical comparison misses 161 rows.",
        parent_sha256=sha256(SOURCE),
        selected_radii=selected,
        restricted_radii=rr,
        rows=dict(
            train=len(ix),
            test=int(target[n:].sum()),
            prior_common=int(hard.sum()),
            covered=int(hard[ix].sum()),
            still_wrong=int(still.sum()),
        ),
        validation=result,
        score_fields=["net", "log_gain"],
        controls={k: score(y, refs, v) for k, v in controls.items()},
        rotation=rotate(ix, side, pos, z, y, refs, blocks, score(y, refs, main)),
    )
    save("f_density", ids, y, g, refs, target, main, report, keys=PANELS)
    for k, row in result.items():
        print(
            k, row.get("correct"), row["net"], row["log_gain"], row["orders"]["interval"], row.get("by_fold")
        )
    print(report["rows"], report["rotation"], report["test"])
    print(report["controls"]["training_only"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
