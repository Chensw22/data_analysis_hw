"""Stress the fixed down-only file with the test roster held constant."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import extended_vote as ev

PROTOCOL = "3c8e08be"
SEED = 20270220
DRAWS = 10000
equal = np.testing.assert_array_equal


def lower(counts, candidates, common):
    fixed, harmed = counts[..., 0], counts[..., 1]
    total = fixed + harmed
    share = np.divide(fixed, total, out=np.zeros_like(fixed, dtype=float), where=total > 0)
    return 2 * np.maximum(0, candidates * share - (candidates - common)) - common


def samples(values, unit, rng):
    _, idx = np.unique(unit, return_inverse=True)
    a = np.zeros((idx.max() + 1, values.shape[1]), int)
    np.add.at(a, idx, values)
    table, counts = np.unique(a, axis=0, return_counts=True)
    draws = rng.multinomial(len(a), counts / len(a), DRAWS) @ table
    equal(a.sum(0), values.sum(0))
    return draws


def evaluate(data, bins, targets):
    # Collapse precomputed joint cells on the same bootstrap draws in every comparison.
    masks = np.arange(max(bins) + 1)[:, None] == bins
    counts = np.stack([data[:, m, :].sum(1) for m in masks], axis=1)
    m, c = (masks @ targets).T
    est = lower(counts, m, c)
    fixed, harmed = counts[0].T
    part = est[0]
    assert np.all(np.abs(est) <= c + 1e-10)
    for i in range(len(c)):
        n = int(fixed[i] + harmed[i])
        val = max(-c[i], (fixed[i] - harmed[i]) * m[i] / n - (m[i] - c[i])) if n else -c[i]
        np.testing.assert_allclose(part[i], val, rtol=0, atol=1e-12)
    net = est.sum(1)

    def interval(z):
        return np.quantile(z, [0.025, 0.975]).round(4).tolist()

    return dict(
        cells=np.column_stack((fixed, harmed, m, c)).tolist(),
        contribution=part.round(4).tolist(),
        unsupported=int(c[(fixed + harmed) == 0].sum()),
        point=round(float(net[0]), 4),
        without_largest=round(float(net[0] - max(part)), 4),
        leave_one_fold_out=net[1:6].round(4).tolist(),
        booking=interval(net[6 : 6 + DRAWS]),
        block=interval(net[6 + DRAWS :]),
    )


def run():
    args, cell, _ = ev.stage.roster()
    x, y, g, ids = args
    n = len(y)
    parent = json.loads((ev.me.REPORT / "extended_full.json").read_text())
    p = parent["packet"]
    path = ev.ROOT / p["file"]
    assert p["saved"] and ev.me.sha(path) == p["sha256"]
    candidates = pd.read_csv(path)
    j, f, _, down, ref, _, _ = ev.held(args, cell, False)
    names, actual, flags, _ = ev.full(args, cell, False)
    equal(candidates.PassengerId, names)
    equal(candidates.Transported, actual & ~flags[0])
    move = down & ref
    chosen = j[move]
    truth = y[chosen]
    equal([len(chosen), truth.sum(), flags[0].sum(), flags[1].sum()], [186, 61, 75, 7])
    age = x.Age.to_numpy(float)
    age_group = (age >= 25).astype(int) + (age >= 45).astype(int)
    sleep = x.CryoSleep.eq("True").fillna(False).to_numpy(int)
    solo = x.BookingSize.eq(1).to_numpy(int)
    equal(solo, np.bincount(g)[g] == 1)
    stratum = age_group * 4 + sleep * 2 + solo
    mat = np.zeros((n, 24), int)
    mat[chosen, stratum[chosen] * 2 + truth] = 1
    targets = np.zeros((12, 2), int)
    np.add.at(targets, stratum[n:], np.column_stack((flags[0] | flags[1], flags[0])).astype(int))
    fold = np.zeros((5, 24), int)
    np.add.at(fold, f[move], mat[chosen])
    total = mat.sum(0)
    equal(fold.sum(0), total)
    rng = np.random.default_rng(SEED)
    blocks = (g[:n] - 1) // 128
    data = np.vstack([total, total - fold, samples(mat, g[:n], rng), samples(mat, blocks, rng)]).reshape(
        -1, 12, 2
    )
    cells = np.arange(12)
    stats = {}
    for key, bins in {"joint": cells, "all": cells * 0, "age": cells // 4, "sleep_solo": cells % 4}.items():
        row = evaluate(data, bins, targets)
        stats[key] = row
        print(key, {k: v for k, v in row.items() if k not in ("cells", "contribution")}, flush=True)
    table = np.array(stats["age"]["cells"])
    equal(table[:, :2], np.array(parent["train"])[:, :2])
    equal(table[:, 2], np.array(parent["test"])[:, :2].sum(1))
    equal(table[:, 3], np.array(parent["test"])[:, 0])
    main = stats["joint"]
    passed = (
        main["unsupported"] == 0
        and min(main["booking"][0], main["block"][0], *main["leave_one_fold_out"]) > 0
    )
    report = dict(
        protocol=PROTOCOL,
        sha256=p["sha256"],
        seed=SEED,
        draws=DRAWS,
        bookings=len(np.unique(g[:n])),
        blocks=len(np.unique(blocks)),
        joint_order="4*age group + 2*explicitly asleep + single passenger booking. Groups: under 25 or missing, 25 to 44, 45 and above.",
        columns=["development_fixed", "development_harmed", "test_simulated", "test_common"],
        results=stats,
        passed=bool(passed),
        limits="Conditional stress test only. The roster is fixed. Transfer of the development fraction within each stratum is assumed. Bootstrap intervals omit refitting and past model selection. No test labels, leaderboard responses or uploads.",
    )
    (ev.me.REPORT / "roster_shift.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
