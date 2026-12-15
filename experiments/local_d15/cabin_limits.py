"""Retrospective error certificates for registration rules. No inferred labels leave the analysis."""

import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from threadpoolctl import threadpool_limits
from experiments.local_d15 import proper_scores as ps

PROTOCOL = "4b2e7259"
FEES = ps.lin.FEES
REG = ["HomePlanet", "Deck", "Side", "Age", "CryoSleep", "VIP", "Destination", "BookingSize"]


def conflicts(frame, y, coarse, monotone):
    table = frame[REG].copy()
    if coarse:
        table["Age"] = np.digitize(frame.Age.fillna(-1), [0, 1, 5, 13, 18, *range(25, 80, 5)])
    if monotone:
        table["paid"] = frame[FEES].sum(axis=1) > 0
        table["missing"] = frame[FEES].isna().to_numpy() @ (1 << np.arange(len(FEES)))
    else:
        table[FEES] = frame[FEES]
    values = frame[FEES].fillna(0).to_numpy(float) * np.array([-1, 1, 1, -1, -1])
    left = []
    right = []
    for idx in table.groupby(list(table), dropna=False, sort=False).indices.values():
        if len(idx) < 2:
            continue
        a, b = idx[y[idx]], idx[~y[idx]]
        if len(a) == 0 or len(b) == 0:
            continue
        i, j = np.where((values[a, None] <= values[b]).all(2))
        if not monotone:
            assert len(i) == len(a) * len(b)
        left.append(a[i])
        right.append(b[j])
    return np.concatenate(left), np.concatenate(right)


def check_cover(M, matching):
    # Start at unmatched positive examples. The complement of reachable positives
    # and all reachable negatives give an error set covering every conflict.
    used = matching >= 0
    left = ~used
    while True:
        right = left.astype(np.int64) @ M > 0
        nxt = left.copy()
        nxt[used] |= right[matching[used]]
        if np.array_equal(nxt, left):
            break
        left = nxt
    assert np.sum(~left) + np.sum(right) == np.sum(used)
    assert len(np.unique(matching[used])) == used.sum()
    if used.any():
        assert np.asarray(M[np.flatnonzero(used), matching[used]]).sum() == used.sum()
    rr, cc = M.nonzero()
    assert not (left[rr] & ~right[cc]).any()


def lane(first, second, position, active):
    a, i = np.unique(first, return_inverse=True)
    b, j = np.unique(second, return_inverse=True)
    A, B = position[a[i]], position[b[j]]
    tied = A == B
    knots = np.unique((A + B)[~tied])
    # Compare doubled center positions. A midpoint tie keeps both directions and can never improve
    # the minimum; the open cells on either side include one weak ordering each.
    centers = np.r_[knots.astype(float) - 0.5, knots[-1] + 0.5] if len(knots) else np.zeros(1)
    weight = np.ones(len(i), np.int8)

    def count(mask, verify=False):
        M = csr_matrix((weight[mask], (i[mask], j[mask])), shape=(len(a), len(b)))
        k = maximum_bipartite_matching(M, perm_type="column")
        if verify:
            check_cover(M, k)
        return int((k >= 0).sum())

    no_position = count(np.ones(len(i), bool), True)
    fixed = count(abs(A - 950) >= abs(B - 950), True)
    optimum = no_position
    selected = None
    for v in centers:
        mask = tied | np.where(A < B, v > A + B, v < A + B)
        value = count(mask)
        if value < optimum or selected is None:
            optimum = value
            selected = v
    assert optimum == count(abs(2 * A - selected) >= abs(2 * B - selected), True)
    assert optimum <= fixed <= no_position
    return np.array([no_position, fixed if active else no_position, fixed, optimum, len(centers)])


def assess(pair, lane_id, position, solo, f, only_solo=False):
    a, b = pair
    assert (lane_id[a] == lane_id[b]).all() and (solo[a] == solo[b]).all()
    keep = (f[a] == f[b]) & (solo[a] if only_solo else True)
    a, b = a[keep], b[keep]
    keys = f[a] * 100 + lane_id[a]
    totals = np.zeros(5, int)
    for u in np.unique(keys):
        use = keys == u
        totals += lane(a[use], b[use], position, u % 100 in (0, 1))
    return dict(zip(("constant", "starboard", "both", "free", "cells"), map(int, totals), strict=True))


def interval(frame, y, position, fold, coarse, mask):
    # The best single interval is the largest subarray of signed counts at distinct cabin numbers.
    table = frame[REG + FEES].copy()
    if coarse:
        table["Age"] = np.digitize(frame.Age.fillna(-1), [0, 1, 5, 13, 18, *range(25, 80, 5)])
    table["split"] = fold
    constant = best = 0
    for idx in table.groupby(list(table), dropna=False, sort=False).indices.values():
        if len(idx) < 2:
            continue
        idx = idx[mask[idx]]
        ones = int(y[idx].sum())
        if not 0 < ones < len(idx):
            continue
        constant += min(ones, len(idx) - ones)
        _, codes = np.unique(position[idx], return_inverse=True)
        z = np.bincount(codes, weights=2 * y[idx].astype(int) - 1).astype(int)
        s = np.r_[0, z.cumsum()]
        best += ones - int(np.max(s - np.minimum.accumulate(s)))
    return best, constant


def run():
    (x, y, g, _), panels, folds, *_ = ps.references()
    n = len(y)
    x = x.iloc[:n]
    y = y.astype(bool)
    assert list(FEES) == ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
    assert "Transported" not in x
    solo = x.BookingSize.eq(1).to_numpy(bool)
    ps.cv.equal(solo, np.bincount(g)[g[:n]] == 1)
    position = x.CabinNumber.fillna(-1).to_numpy(int)
    ps.cv.equal(position, x.CabinNumber.fillna(-1))
    lane_key = (x.Deck + x.Side).fillna("?").to_numpy()
    codes = {key: j for j, key in enumerate(["FS", "GS", *sorted(set(lane_key) - {"FS", "GS"})])}
    lanes = np.array([codes[c] for c in lane_key])
    assert len(codes) < 100 and np.array_equal(lane_key == "?", position == -1)
    pairs = {(age, pay): conflicts(x, y, age, pay) for age in (False, True) for pay in (False, True)}
    results = {}
    splits = [("all", np.zeros(n, int)), ("solo", np.zeros(n, int)), *zip(panels, folds, strict=True)]
    for name, f in splits:
        scores = {}
        for (coarse, mono), p in pairs.items():
            label = ("band" if coarse else "exact") + ("_ordered" if mono else "_bills")
            score = assess(p, lanes, position, solo, f, name == "solo")
            if not mono:
                best, flat = interval(x, y, position, f, coarse, solo if name == "solo" else np.ones(n, bool))
                assert flat == score["constant"] and best <= score["free"]
                score["interval"] = best
            scores[label] = score
        for level in ("constant", "starboard", "both", "free"):
            for a, b in (
                ("exact_bills", "exact_ordered"),
                ("band_bills", "band_ordered"),
                ("exact_bills", "band_bills"),
                ("exact_ordered", "band_ordered"),
            ):
                assert scores[a][level] <= scores[b][level]
        print(name, [list(row.values()) for row in scores.values()], flush=True)
        results[name] = scores
    assert results["all"]["exact_bills"]["constant"] == 231
    assert results["solo"]["exact_bills"]["constant"] == 177
    report = dict(
        protocol=PROTOCOL,
        rows=n,
        solo=int(solo.sum()),
        target_correct=int(np.ceil(0.98 * n)),
        allowed_errors=int(n - np.ceil(0.98 * n)),
        scenarios=results,
        limits="Hindsight minimum error counts, not predictions. Rules cannot use booking ID, names, neighboring records or companion attributes. Multiple folds allow different classifiers and centers. The solo row gives the remaining passengers unrestricted correct predictions. Cells counts center intervals evaluated over lanes with conflicts.",
    )
    (ps.cv.REPORT / "cabin_limits.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
