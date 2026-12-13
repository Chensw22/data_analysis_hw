"""Cross-fit a sleep contrast among companions not recorded with the same last name."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d14.booking3 import BLOCK_DIR, WIDTH, split
from experiments.local_d14.payer_pair import KEYS, parent, save
from experiments.local_d14.roster_contrasts import (
    CACHE,
    ROOT,
    profiles,
    evaluate,
    signals,
    score,
    sha256,
    odds,
    compare,
    paired,
)

BASE = CACHE / "mars_neighborhood.npz"
BLOCK = BLOCK_DIR / "comparison.npz"
PANELS = (*KEYS, "block")
PENALTY = 16


def baseline():
    x, y, g, ids, refs, hard, blocks = parent(BASE)
    n = len(y)
    with np.load(BLOCK) as z:
        for k, v in dict(ids=ids[:n], y=y, group=g[:n]).items():
            np.testing.assert_array_equal(z[k], v)
        refs["block"] = np.r_[z["mars_neighborhood"], refs["aligned"][n:]]
        for i in range(4):
            t, q = split(g, n, i, True)
            np.testing.assert_array_equal(q, np.flatnonzero(z["fold"] == i))
            p = z[f"inner{i}"]
            assert p.shape == t.shape and np.all((p > 0) & (p < 1))
            blocks.append(("block", t, q, y[t] - p, p * (1 - p)))
    for name in ("second_fares", "neighborhoods"):
        with np.load(CACHE / f"{name}.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids)
            np.testing.assert_array_equal(z["y"], y)
            hard &= np.all([(z[k][:n] >= 0.5) != y for k in ("chosen", "aligned", "third")], axis=0)
    hard &= np.all([(refs[k][:n] >= 0.5) != y for k in PANELS], axis=0)
    assert hard.sum() == 795
    return x, y, g, ids, refs, hard, blocks


def design(x, ids, g):
    raw = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{part}.csv", usecols=["PassengerId", "Name"])
            for part in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(raw.PassengerId, ids)
    names = pd.factorize(raw.Name.str.split().str[-1])[0]
    asleep = x.CryoSleep.eq("True").fillna(False).to_numpy(bool)
    size = np.bincount(g)[g]
    target = (profiles(x, g)[0] == 4) & (size > 1)
    rows = np.flatnonzero(target)
    # One row per possible directed edge within the same order. Exclude self even for missing names.
    i = np.repeat(rows, size[rows])
    start = np.r_[0, np.cumsum(np.bincount(g))]
    offset = np.arange(len(i)) - np.repeat(np.cumsum(size[rows]) - size[rows], size[rows])
    j = np.argsort(g, kind="stable")[start[g[i]] + offset]
    np.testing.assert_array_equal(g[i], g[j])
    keep = i != j
    i, j = i[keep], j[keep]
    np.testing.assert_array_equal(np.bincount(i, minlength=len(g))[rows], size[rows] - 1)
    return rows, i, j, names, asleep, size


def feature(i, j, names, asleep, size):
    other = (names[i] < 0) | (names[i] != names[j])
    a = np.bincount(i[other & asleep[j]], minlength=len(size)).astype(float)
    b = np.bincount(i[other & ~asleep[j]], minlength=len(size)).astype(float)
    return (a * a - b * b) / np.maximum(size - 1, 1) ** 2


def randomize(data, z, g, y, refs, blocks, observed, repeats=1000, seed=20261228):
    rows, i, j, names, asleep, size = data
    n = len(y)
    ix = rows[rows < n]
    rng = np.random.default_rng(seed)
    used = np.unique(g[ix])
    idx = np.flatnonzero(np.isin(g, used) & (names >= 0))
    order = idx[np.argsort(g[idx], kind="stable")]
    groups = np.split(order, 1 + np.flatnonzero(np.diff(g[order])))
    values = np.tile(names, (repeats + 1, 1)).astype(np.int16)
    np.testing.assert_array_equal(values[0], names)
    for a in groups:
        if np.unique(names[a]).size > 1:
            values[1:, a] = rng.permuted(values[1:, a], axis=1)
    # Refit each of the coefficient estimates under every shuffled assignment.
    design = np.stack([feature(i, j, v, asleep, size)[ix] for v in values])
    np.testing.assert_array_equal(design[0], z[ix])
    return shuffle_counts(ix, design, g, y, refs, blocks, observed, seed)


def shuffle_counts(ix, design, g, y, refs, blocks, observed, seed):
    repeats = len(design) - 1
    inv = np.full(len(g), -1)
    inv[ix] = np.arange(len(ix))
    restricted = []
    for key, t, q, d, w in blocks:
        take = inv[t] >= 0
        restricted.append((key, inv[t[take]], inv[q][inv[q] >= 0], d[take], w[take]))
    delta = signals(design, restricted, len(ix), PENALTY)[0]
    hits = {}
    for k in PANELS:
        old = odds(refs[k][ix])
        new = old + delta[k]
        net = ((new >= 0) == y[ix]).sum(1) - ((old >= 0) == y[ix]).sum()
        ll = (np.logaddexp(0, old) - np.logaddexp(0, new) + y[ix] * delta[k]).sum(1)
        result = np.c_[net, ll.round(3)]
        np.testing.assert_array_equal(result[0], observed[k])
        hits[k] = result[1:] >= result[0]
    hits["joint"] = np.logical_and.reduce(list(hits.values()))
    return dict(
        seed=seed,
        repeats=repeats,
        fields=["net", "log_gain"],
        at_least_observed={k: v.sum(0).tolist() for k, v in hits.items()},
    )


def assess(z, g, y, refs, hard, blocks):
    n = len(y)
    full = signals(z, blocks, n, PENALTY)
    validation = evaluate(y, g, refs, hard, full)
    for k, src in (("aligned", "fresh"), ("third", "third"), ("block", "block")):
        row = validation[k]
        row["by_fold"] = [
            compare(y, refs[k], full[0][k], q)["net"] for tag, _, q, _, _ in blocks if tag == src
        ]
        assert sum(row["by_fold"]) == row["net"]
    validation["block"]["block_interval"] = paired(
        (g[:n] - 1) // WIDTH, y, refs["block"][:n], full[0]["block"]
    )["interval"]
    remaining = hard.copy()
    for k in PANELS:
        remaining &= (odds(refs[k][:n]) + full[0][k] >= 0) != y
    fit = {}
    for k, t, _, d, w in blocks:
        fit.setdefault(k, []).append(float((z[t] @ d) / (PENALTY + z[t] ** 2 @ w)))
    return full, validation, remaining, fit


def run():
    x, y, g, ids, refs, hard, blocks = baseline()
    n = len(y)
    data = design(x, ids, g)
    rows, i, j, names, sleep, size = data
    z = feature(i, j, names, sleep, size)
    complete = np.bincount(g, weights=names < 0)[g] == 0
    full, validation, remaining, fit = assess(z, g, y, refs, hard, blocks)
    report = dict(
        method="Earth route without positive charges in a group. Exclude self and companions with the same observed last name. A counts other companions recorded asleep, B the rest. Use (A^2-B^2)/(booking size-1)^2. Estimate one coefficient on inner residuals of each training split with penalty 16.",
        limits="Development only. Selected after roughly 1700 exploratory comparisons. Shuffling known last names within bookings preserves missing positions and does not account for selection. Missing names cannot establish kinship. The historical replay covers 8532 rows. Alternate and all development panels cover 8693.",
        parents={p.name: sha256(p) for p in (BASE, BLOCK)},
        coefficients=fit,
        rows=dict(
            eligible=int(np.sum(rows < n)),
            nonzero=int(np.count_nonzero(z[:n])),
            test_nonzero=int(np.count_nonzero(z[n:])),
            prior_errors=int(hard.sum()),
            covered=int(np.sum(hard & (z[:n] != 0))),
            still_wrong=int(remaining.sum()),
        ),
        validation=validation,
        score_fields=["net", "log_gain"],
        complete_names=score(y, refs, signals(z * complete, blocks, n, PENALTY)),
        sensitivity={str(p): score(y, refs, signals(z, blocks, n, p)) for p in (8, 12, 20, 32)},
        shuffle=randomize(data, z, g, y, refs, blocks, score(y, refs, full)),
    )
    save("companion_sleep", ids, y, g, refs, z, full, report, keys=PANELS)
    for k, row in validation.items():
        print(k, row.get("correct"), row["net"], row["log_gain"], row["common"]["fixed"], row.get("by_fold"))
    print(report["rows"], report["shuffle"], report["test"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
