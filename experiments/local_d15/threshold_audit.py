"""Check the probability boundary on paired holdouts, accounting for repeated bookings."""

import json

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.local_d15 import full_roster as fr
from experiments.local_d15.full_roster import sc, cv


def jump(p, y, g, cut=0.5, width=0.1):
    # Fit each side and each partition separately, then average the two intercept differences.
    groups, inv = np.unique(g, return_inverse=True)
    influence = np.zeros((len(groups), len(p)))
    slopes = []
    endpoints = []
    counts = []
    for j, prob in enumerate(p):
        x = (prob - cut) / width
        beta = []
        size = []
        for sign in (-1, 1):
            use = (abs(x) < 1) & ((x >= 0) == (sign == 1))
            size.append(int(use.sum()))
            if size[-1] < 3 or np.ptp(x[use]) == 0:
                return dict(insufficient_rows=True)
            z = np.column_stack([np.ones(size[-1]), x[use]])
            w = z.T * (1 - abs(x[use]))
            matrix = np.linalg.solve(w @ z, w)
            b = matrix @ y[use]
            beta.append(b)
            v = matrix[0] * (y[use] - z @ b)
            np.add.at(influence[:, j], inv[use], sign * v)
        counts.append(size)
        endpoints.append([a[0] for a in beta])
        slopes.append([a[1] / width for a in beta])
    d = np.diff(endpoints, axis=1).ravel()
    se = np.sqrt((influence**2).sum(0))
    mean = d.mean()
    sigma = np.linalg.norm(influence.mean(1))
    return dict(
        rows=counts,
        limits=np.round(endpoints, 5).tolist(),
        slopes=np.round(slopes, 5).tolist(),
        jump=d.round(5).tolist(),
        se=se.round(5).tolist(),
        average=np.round([mean, mean - 1.96 * sigma, mean + 1.96 * sigma], 5).tolist(),
    )


def summarize(p, y, g):
    hard = (p >= 0.5) == y
    share = np.clip((p - 0.45) / 0.1, 0, 1)
    soft = np.where(y, share, 1 - share)
    return dict(
        correct=hard.sum(1).tolist(),
        average_over_thresholds=soft.sum(1).round(3).tolist(),
        hard_minus_average=(hard - soft).sum(1).round(3).tolist(),
        common_mistakes=int((~hard.any(0)).sum()),
        estimate=jump(p, y, g),
    )


def run():
    x, y, g, ids = cv.b.load_manifest()
    n = len(y)
    cell = cv.at.profiles(x, g)[0][:n]
    _, final, design, hashes = sc.inputs(y, g, ids)
    stages = expit(design[0][1:, :, 1:].cumsum(2))
    p = final[1:]
    np.testing.assert_allclose(stages[:, :, -1], p, atol=1e-12, rtol=0)
    cv.equal(stages[:, :, -1] >= 0.5, p >= 0.5)
    stages[:, :, -1] = p
    assert not np.intersect1d(g[:n], g[n:]).size
    g = g[:n]
    by_group = {}
    for i, name in enumerate(fr.NAMES):
        use = cell == i
        by_group[name] = summarize(p[:, use], y[use], g[use])
    by_stage = {
        key: summarize(s, y, g)
        for key, s in zip((*cv.replay.CHECKPOINTS, "combined"), stages.transpose(2, 0, 1), strict=True)
    }
    ref = by_stage["combined"]
    equal = np.testing.assert_array_equal
    equal(ref["common_mistakes"], 1140)
    equal(sum(r["common_mistakes"] for r in by_group.values()), 1140)
    equal(np.sum([v["correct"] for v in by_group.values()], axis=0), [7497, 7496])
    cuts = {str(j / 100): jump(p, y, g, cut=j / 100) for j in range(30, 71, 5)}
    widths = {str(w): jump(p, y, g, width=w) for w in (0.05, 0.1, 0.15)}
    assert ref["estimate"] == cuts["0.5"] == widths["0.1"]
    report = dict(
        protocol="4e264216",
        source=hashes,
        splits=[6, 12],
        stages=by_stage,
        profiles=by_group,
        thresholds=cuts,
        widths=widths,
        limits="Exploratory after inspecting score bins. Weighted local regressions use a separate intercept and slope on each side and each split. Cluster sandwich intervals condition on frozen predictions and share orders across both partitions. Discreteness, composition and repeated development can all affect these estimates.",
    )
    for key, r in by_stage.items():
        print(key, r["correct"], r["hard_minus_average"], r["estimate"]["average"])
    print("thresholds", {k: v["average"] for k, v in cuts.items()})
    print("widths", {k: v["average"] for k, v in widths.items()})
    (cv.REPORT / "threshold_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
