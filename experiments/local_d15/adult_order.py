"""Condition the within-order sequence randomization on the order within each surname."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import companion_sleep
from experiments.local_d15.child_sleep import REPORT, at, evaluate

NAMES = ("different_adult", "same_adult", "all_adult", "different_paid", "different_minor", "sign")


def interleave(g, pos, names, groups, seed=20270209, count=999):
    rng = np.random.default_rng(seed)
    table = np.tile(pos, (count, 1)).astype(np.int8)
    for group in groups:
        rows = np.flatnonzero((g == group) & (names >= 0))
        rows = rows[np.argsort(pos[rows])]
        loc = pos[rows]
        shuffled = loc[rng.random((count, len(rows))).argsort(1)]
        for k in np.unique(names[rows]):
            same = names[rows] == k
            table[:, rows[same]] = np.sort(shuffled[:, same], axis=1)
        assert (np.sort(table[:, rows], axis=1) == loc).all()
    return table


def design(x, g, ids, n):
    rows, i, j, names, _, size = companion_sleep.design(x, ids, g)
    pos = np.array([int(v.split("_")[1]) - 1 for v in ids])
    assert np.all((pos >= 0) & (pos < size)) and len(np.unique(8 * g + pos)) == len(g)
    both = (names[i] >= 0) & (names[j] >= 0)
    same = both & (names[i] == names[j])
    diff = both & ~same
    age = x.Age.to_numpy(float)
    paid = at.profiles(x, g)[0] < 4
    adult = age[j] >= 18
    use = diff & adult

    def net(mask):
        return np.bincount(i[mask], weights=np.sign(pos[i[mask]] - pos[j[mask]]), minlength=len(g))

    main = net(use)
    assert not np.any(main[size == 1])
    features = np.vstack(
        [
            main,
            net(same & adult),
            net(both & adult),
            net(diff & paid[j]),
            net(diff & (age[j] < 18)),
            np.sign(main),
        ]
    )
    eligible = rows[rows < n]
    active = use & (i < n)
    groups = np.unique(g[i[active]])
    sh = interleave(g[:n], pos[:n], names[:n], groups)
    a, b = i[active], j[active]
    possible = np.zeros((len(sh), len(eligible)))
    for u, v in zip(a, b, strict=True):
        possible[:, np.searchsorted(eligible, u)] += np.sign(sh[:, u] - sh[:, v])
    assert not np.any(sh[:, names[:n] < 0] != pos[:n][names[:n] < 0])
    info = dict(
        edges=len(a),
        orders=len(groups),
        positive=int((main[:n] > 0).sum()),
        negative=int((main[:n] < 0).sum()),
        test_positive=int((main[n:] > 0).sum()),
        test_negative=int((main[n:] < 0).sum()),
    )
    return eligible, np.vstack([features[:, eligible], possible]), info


def run():
    x, y, g, ids, base = at.inputs()
    i, z, coverage = design(x, g, ids, len(y))
    print(coverage, flush=True)
    stats, parts = evaluate(x, y, g, ids, base, i, z, NAMES)
    delta = np.stack([((out[0] >= 0.5) == y[i]).astype(int) - ((p >= 0.5) == y[i]) for p, out in parts])
    a = np.bincount(g[i], weights=delta.mean(0))
    omit = dict(
        largest=round(float(a.max()), 4),
        net_without=round(float(a.sum() - a.max()), 4),
        positive=int((a > 0).sum()),
        negative=int((a < 0).sum()),
    )
    print(omit)
    meta = dict(
        protocol="03dd4091",
        panels=at.up.PANELS,
        arms=NAMES,
        order=["mean", "lower", "upper"],
        coverage=coverage,
        leave_one_out=omit,
        limits="Fixed predictions when omitting one order. The control preserves names and order within each surname. Data were inspected before the comparison.",
        **stats,
    )
    (REPORT / "adult_order.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
