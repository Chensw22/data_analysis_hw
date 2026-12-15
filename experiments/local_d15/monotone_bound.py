"""Retrospective order constraints on saved scores. No passenger decisions are exported."""

import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from threadpoolctl import threadpool_limits
from experiments.local_d15.unanimous_budget import cv, sc, sm, sv, tw

PROTOCOL = "380f826c"
CELLS = ("earth_F_paid", "earth_other_paid", "mars_paid", "other_paid", "earth_zero", "other_zero")
NAMES = ("six_and_twelve", "eight", "all", "with_endpoints")


def certificate(score, yes):
    # A correct positive forces all dominating negatives to be errors.
    pos, neg = score[yes], score[~yes]
    if not len(pos) or not len(neg):
        return 0, 0
    edge = np.all(pos[:, None, :] <= neg[None, :, :], axis=2)
    match = maximum_bipartite_matching(csr_matrix(edge), perm_type="column")
    used = match >= 0
    size = int(used.sum())
    assert len(np.unique(match[used])) == size and edge[used, match[used]].all()
    # From free positive vertices, alternate arbitrary edges and matched back-edges.
    # A matched forward edge leads only to an already reachable vertex.
    left = ~used
    while True:
        right = edge[left].any(axis=0)
        more = left.copy()
        more[used] = right[match[used]]
        if np.array_equal(more, left):
            break
        assert np.all(~left | more)
        left = more
    assert (~left).sum() + right.sum() == size
    # Upward closure of the uncovered positives is feasible and makes exactly size errors.
    assert not edge[left][:, ~right].any()
    keep = np.all(pos[left, None, :] <= pos[None, :, :], axis=2).any(0)
    assert (~keep).sum() + right.sum() == size
    return size, int(edge.sum())


def inputs():
    x, y, g, ids = cv.b.load_manifest()
    n = len(y)
    fold, final, _, hashes = sc.inputs(y, g, ids)
    cell = cv.at.profiles(x, g)[0][:n]
    with np.load(tw.OUT / "replay.npz") as z:
        groups = sm.vote_groups(z, y, g, ids, fold)
    full = np.vstack(list(groups.values()))
    assert full.shape == (26, n)
    cv.equal(full[6:8], final[1:])
    correct = np.isfinite(full) & ((full >= 0.5) == y)
    cv.equal((~correct.any(0)).sum(), 674)
    pay, _, arrays = sv.lin.design(x, g, ids)
    i = pay[pay < n]
    endpoints = np.mean([sv.forecast(i, arrays, fold % m, y, g)[:2] for m in (6, 12)], axis=0)
    assert len(i) == 3200 and (endpoints[0] <= endpoints[1]).all()
    extra = np.full((2, n), np.nan)
    extra[:, i] = endpoints
    grid = np.vstack([full, extra]).T
    cv.equal((~(np.isfinite(grid) & ((grid >= 0.5) == y[:, None])).any(1)).sum(), 524)
    assert ((grid[np.isfinite(grid)] >= 0) & (grid[np.isfinite(grid)] <= 1)).all()
    return y.astype(bool), fold, cell, grid, hashes


def count(y, fold, cell, grid):
    # Use the same groups even for the two-score comparison.
    keys, group = np.unique(np.c_[fold, cell, np.isfinite(grid)], axis=0, return_inverse=True)
    result = np.zeros((4, 6, 12, 2), int)
    for j, key in enumerate(keys):
        f, c = key[:2]
        idx = group == j
        for k, cols in enumerate((slice(6, 8), slice(8), slice(26), slice(28))):
            score = grid[idx, cols]
            keep = key[2:][cols].astype(bool)
            assert np.isfinite(score[:, keep]).all() and np.isnan(score[:, ~keep]).all()
            result[k, c, f] += certificate(score[:, keep], y[idx])
    assert np.all(np.diff(result, axis=0) <= 0)
    summary = {}
    limit = len(y) - int(np.ceil(0.98 * len(y)))
    for name, row in zip(NAMES, result, strict=True):
        errors, edges = row.sum(axis=(0, 1)).tolist()
        best = len(y) - errors
        summary[name] = dict(
            conflicts=edges,
            min_errors=errors,
            max_correct=best,
            max_accuracy=best / len(y),
            short_of_98=max(errors - limit, 0),
            by_cell=row[:, :, 0].sum(1).tolist(),
            by_fold=row[:, :, 0].sum(0).tolist(),
        )
        print(name, errors, best, summary[name]["by_cell"])
    return dict(
        groups=len(keys),
        n=len(y),
        max_errors=limit,
        cells=CELLS,
        sizes=np.bincount(cell).tolist(),
        bounds=summary,
    )


def run():
    y, fold, cell, grid, hashes = inputs()
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        **count(y, fold, cell, grid),
        limits="Exact in-sample upper bounds on arbitrary coordinatewise nondecreasing classifiers of these fixed scores, separately by fold, cell, and availability. Labels are used only to calculate the bounds. New inputs, retraining, and nonmonotone rules are outside this class.",
    )
    (cv.REPORT / "monotone_bound.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
