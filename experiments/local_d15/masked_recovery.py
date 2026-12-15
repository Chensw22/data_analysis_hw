"""Estimate the value of high-confidence input repairs with paired masked examples."""

import json
import resource
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import origin_restore as origin, restored_neighbors as rn
from experiments.local_d15.origin_restore import cv, trees, ps

PROTOCOL = "4fbbed3a"
SEED = 1401
GROUPS = ("planet", "cabin", "sleep", "vip", "zero_charge")
NAMES = ("all", *GROUPS, "full_shift", "unaugmented")
CABIN = ["Deck", "Side", "CabinNumber"]
MASKS = [["HomePlanet"], CABIN, ["CryoSleep"], ["VIP"], *[[f] for f in trees.FEES]]


def repairs(x, g, ids):
    within, filled, _ = origin.planets(x, g, ids)
    complete, exact = rn.recover(x, ids)
    cross = within.isna() & filled.notna()
    complete.loc[cross, "HomePlanet"] = filled[cross]
    positive = x[trees.FEES].sum(axis=1) > 0
    known_sleep = x.CryoSleep.eq("True").fillna(False)
    known_earth = filled.eq("Earth").fillna(False)
    zero = known_sleep | x.Age.le(12).fillna(False)
    assert not (zero & positive).any()
    assert not (known_earth & x.VIP.eq("True")).any()
    assert (known_earth & x.VIP.notna()).sum() == 6850
    awake = positive & x.CryoSleep.isna()
    regular = known_earth & x.VIP.isna()
    fill = zero & x[trees.FEES].isna().any(axis=1)
    complete.loc[awake, "CryoSleep"] = "False"
    complete.loc[regular, "VIP"] = "False"
    complete.loc[fill, trees.FEES] = x.loc[fill, trees.FEES].fillna(0.0)
    variants = [x, complete]
    masks = np.array([cross, exact, awake, regular, fill], bool)
    for cols, mask in zip([*MASKS[:4], trees.FEES], masks, strict=True):
        d = x.copy()
        d[cols] = complete[cols]
        cv.equal((x[cols].isna() & d[cols].notna()).any(axis=1), mask)
        variants.append(d)
    for cols in MASKS:
        d = x.copy()
        for col in cols:
            d[col] = d[col].mask(np.ones(len(x), bool))
        variants.append(d)
    return variants, masks


def design(x, g, ids, n):
    variants, masks = repairs(x, g, ids)
    counts = masks.sum(0)
    indices = np.stack([*masks, counts > 0, counts > 1])
    coverage = np.column_stack([indices[:, :n].sum(1), indices[:, n:].sum(1)])
    cv.equal(coverage, [[103, 41], [157, 77], [119, 55], [117, 44], [390, 188], [853, 394], [33, 11]])
    # Use one common encoding, including columns empty in an individual variant.
    groups = []
    for d in variants:
        d["TotalPaid"] = d[trees.FEES].sum(axis=1, min_count=5)
        groups.append(cv.at.profiles(d, g)[0])
    joint = pd.concat(variants, ignore_index=True)
    matrix = trees.table(ids, frame=joint).reshape(len(variants), len(ids), -1)
    cv.equal(matrix[0], trees.table(ids, frame=x))
    D = np.concatenate([matrix, np.eye(6)[np.stack(groups)]], axis=2)
    test = D[:7]
    train = D[[0, *range(7, len(D))]]
    assert len(train) == 10
    cv.equal(test[0, counts == 0], test[1, counts == 0])
    for j, row in enumerate(masks):
        cv.equal(test[j + 2, ~row], train[0, ~row])
    cv.equal(train[0], test[0])
    return train, test, counts > 0, dict(zip((*GROUPS, "total", "multiple"), coverage.tolist(), strict=True))


def panel(data, y, g, ref, splits, offset=0):
    train, test, active, _ = data
    out = np.tile(ref, (len(NAMES), 1))
    seen = np.zeros(len(ref), bool)
    for t, q in splits:
        assert t.max() < len(y) and not np.intersect1d(g[t], g[offset + q]).size
        assert not seen[q].any()
        seen[q] = True
        j = q[active[q + offset]]
        query = test[:, j + offset]
        # Training labels and the ten views have identical order on the first two axes.
        batch = train[:, t].reshape(-1, train.shape[-1])
        augmented = trees.model(batch, np.tile(y[t], len(train)), SEED)
        scores = trees.prediction(augmented, query.reshape(-1, query.shape[-1])).reshape(len(test), -1)
        plain = trees.model(train[0, t], y[t], SEED)
        raw = trees.prediction(plain, query[:2].reshape(-1, query.shape[-1])).reshape(2, -1)
        delta = scores[1:] - scores[0]
        change = np.vstack([0.5 * delta, delta[0], 0.5 * (raw[1] - raw[0])])
        out[:, j] = expit(logit(ref[j]) + change)
        np.testing.assert_allclose(
            logit(out[0, j]) - logit(ref[j]), 0.5 * (logit(out[-2, j]) - logit(ref[j])), rtol=0, atol=1e-8
        )
    assert seen.all() and ((out > 0) & (out < 1)).all()
    return out


def run():
    args, panels, folds, current, _, _, sources = ps.references()
    x, y, g, ids = args
    n = len(y)
    data = design(x.copy(), g, ids, n)
    print(data[-1], flush=True)
    parts = []
    for name, f, ref in zip(panels, folds, current, strict=True):
        splits = ((np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f))
        out = panel(data, y, g, ref, splits)
        parts.append((ref, out))
        print(name, ps.po.paired(y, slice(None), ref, out[0]), flush=True)
    stats = ps.evaluate(args, folds, panels, parts, NAMES)
    a, b = (stats["order"][k] for k in ("all", "unaugmented"))
    ahead = all(a[k][0] > b[k][0] for k in ("net", "log_gain"))
    source = ps.rb.report("route_europa")
    assert source["sha256"] == sources["route_europa"]
    with np.load(trees.ROOT / source["cache"]) as z:
        cv.equal(z["ids"], ids)
        ref = z["full"]
    test = panel(data, y, g, ref, [(np.arange(n), np.arange(len(ref)))], n)
    formal = dict(
        up=((test >= 0.5) & (ref < 0.5)).sum(1).tolist(), down=((test < 0.5) & (ref >= 0.5)).sum(1).tolist()
    )
    peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    stats.update(
        protocol=PROTOCOL,
        panels=panels,
        sources=sources,
        methods=NAMES,
        seed=SEED,
        coverage=data[-1],
        ahead=ahead,
        advance=bool(stats["advance"] and ahead),
        formal=formal,
        peak_mib=peak,
        limits="The comparison reuses development outcomes. Repairs are inferred from visible fields and can be imperfect.",
    )
    print(formal, peak, flush=True)
    (cv.REPORT / "masked_recovery.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
