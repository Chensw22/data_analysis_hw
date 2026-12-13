"""Check whether short-range G-deck residuals persist for jointly held bookings.

A negative association across different folds may arise because the two
predictions use each other's outcomes. Check pairs in the same query first.
"""

import json
import numpy as np
from scipy.special import expit
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from experiments.cabin_party_d14.worker import eligible
from experiments.roster_cells_d14.worker import OUT, split
from experiments.roster_cells_d14.evaluate import prepare, measure
from experiments.roster_cells_d14.audit import audit
from experiments.local_d14.evaluate import odds, REPORT
from experiments.zone_d14.assess import paired

REPS = 255


def design(x, g):
    r = np.flatnonzero(eligible(x))
    orders, first, code = np.unique(g[r], return_index=True, return_inverse=True)
    side = x.Side.eq("S").fillna(False).to_numpy(bool)[r]
    num = x.CabinNumber.to_numpy()[r]
    for a in (side, num):
        np.testing.assert_array_equal(a[first][code], a)
    pos = num[first]
    d = abs(pos[:, None] - pos[None, :])
    same = side[first, None] == side[first][None, :]
    blocks = (pos // 24) + 1000 * side[first]
    near = csr_matrix(same & (d > 0) & (d <= 3))
    wide = csr_matrix(same & (d > 3) & (d <= 48))
    pairs = np.triu(same & (d >= 2) & (d <= 3), k=1).nonzero()
    return r, orders, code, blocks, near, wide, pairs


def delta(state, t, q, g, y, rng):
    r, orders, code, blocks, near, wide, _ = state
    assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
    train = np.isin(r, t)
    held = np.isin(r, q)
    known = np.isin(orders, g[t])
    np.testing.assert_array_equal(known[code], train)
    a = code[train]
    count = np.bincount(a, minlength=len(orders))
    rates = np.bincount(a, weights=y[r[train]], minlength=len(orders))[known] / count[known]
    outer = wide[known, :][:, known]
    size = np.asarray(outer.sum(axis=1)).ravel()
    assert size.min() > 0
    residual = (outer @ rates) / size - rates
    # Preserve side and 24-cabin block, randomizing only the assignment of
    # training deviations to slots. This is a descriptive locality control.
    block = blocks[known]
    permuted = np.empty((len(block), REPS + 1))
    permuted[:, 0] = residual
    for b in np.unique(block):
        ix = np.flatnonzero(block == b)
        rows = ix[rng.random((len(ix), REPS)).argsort(axis=0)]
        permuted[ix, 1:] = residual[rows]
    short = near[code[held], :][:, known]
    return r[held], 0.08 * (short @ permuted), int(size.min())


def correlation(state, n, base, fold_id, y):
    r, orders, code, *_, (a, b) = state
    m = r < n
    count = np.bincount(code[m], minlength=len(orders))
    residue = np.full(len(orders), np.nan)
    residue[count > 0] = (
        np.bincount(code[m], weights=y[r[m]] - base[r[m]], minlength=len(orders))[count > 0]
        / count[count > 0]
    )
    group = np.full(len(orders), -1)
    group[code[m]] = fold_id[r[m]]
    valid = np.isfinite(residue[a] + residue[b])
    joint = group[a] == group[b]
    result = {}
    for name, mask in (("joint", joint), ("different", ~joint), ("pooled", True)):
        use = mask & valid
        result[name] = [int(use.sum()), round(float(np.corrcoef(residue[a[use]], residue[b[use]])[0, 1]), 4)]
    return result


def evaluate():
    ids, g, y, x, refs, parts, region = prepare()
    _, refs["rerouted"] = audit()
    state = design(x, g)
    n = len(y)
    rng = np.random.default_rng(20261214)
    result = dict(
        design="Strict Earth G no observed positive charge. Shift by 0.08 times the sum over training orders 1-3 cabins away, same side, of the difference between the mean at distance 4-48 from that order and its own rate. Train rates by whole booking. Distances and sign selected after reviewing residuals. All labels used in development.",
        pairs="Distance 2-3, same side. Booking mean residual correlation with both orders in one held fold versus different folds. Fold and rerouted retain historic inputs so only use these two for sensitivity.",
        controls="255 seeded reassignments of training deviations within side and block of 24. Descriptive only. Counts at least as large as the observed value.",
        profiles={},
        evaluated=int((state[0] < n).sum()),
    )
    for key, panels in (("fresh", ["strong", "causal"]), ("alt", ["alt"]), ("fold", ["fold", "rerouted"])):
        folds = parts[key]
        change = np.zeros((n, REPS + 1))
        fold_id = np.full(n, -1)
        pooled = np.full(n, np.nan)
        for i, q in enumerate(folds):
            tag = f"{key}{i}"
            t, check = split(tag)
            np.testing.assert_array_equal(q, check)
            fold_id[q] = i
            b, d, _ = delta(state, t, q, g, y, rng)
            change[b] = d
            with np.load(OUT / f"{tag}.npz") as z:
                np.testing.assert_array_equal(z["ids"], ids[q])
                np.testing.assert_array_equal(z["t"], t)
                np.testing.assert_array_equal(z["labels"], y[t])
                pooled[q] = expit(odds(z["pred"]).mean(0))
        tests = {k: refs[k] for k in panels}
        tests.update({key + "_specialists": pooled, key + "_regional": region[key]})
        for k, p in tests.items():
            d = change[:, 0]
            row = measure(y, p, d, folds)
            row["opposite"] = measure(y, p, -d, folds)
            row["orders"] = paired(g, y, p, np.where(np.isfinite(p), d, np.nan))
            row["pairs"] = correlation(state, n, p, fold_id, y)
            ix = np.flatnonzero(np.isfinite(p) & np.any(change != 0, axis=1))
            eta = odds(p[ix, None])
            z = eta + change[ix]
            sign = 1 - 2 * y[ix, None].astype(int)
            gain = np.sum(np.logaddexp(0, sign * eta) - np.logaddexp(0, sign * z), axis=0)
            net = np.sum((z >= 0) == y[ix, None], axis=0) - np.sum((eta >= 0) == y[ix, None])
            assert net[0] == row["net"] and abs(gain[0] - row["log_gain"]) < 0.00051
            row["controls_at_least"] = {
                name: int(np.sum(a[1:] >= a[0])) for name, a in (("gain", gain), ("net", net))
            }
            result["profiles"][k] = row
            print(k, row["net"], row["log_gain"], row["pairs"], row["controls_at_least"], flush=True)
    t, q = split("full")
    i, v, _ = delta(state, t, q, g, y, rng)
    eta = odds(refs["test"][i - n])
    result["test_changes"] = int(np.sum((eta + v[:, 0] >= 0) != (eta >= 0)))
    print("test", result["test_changes"])
    (REPORT / "spacing.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        evaluate()
