"""Conditional features of a receipt given its observable total and weighted service score."""

import json
import numpy as np
from scipy.signal import fftconvolve
from scipy.special import betainc
from threadpoolctl import threadpool_limits
from experiments.local_d15 import adjacent_covariance as ac
from experiments.local_d14.roster_contrasts import FEES

PROTOCOL = "a0ca0cd2"
NAMES = ("both", "rank", "amount", "room", "pairs")
equal = np.testing.assert_array_equal


def features(x, n):
    assert "Transported" not in x
    fee = x[FEES].to_numpy(float)
    i = np.flatnonzero((fee.sum(1) > 0) & x.HomePlanet.eq("Earth").fillna(False).to_numpy(bool))
    equal([(i < n).sum(), (i >= n).sum()], [2561, 1255])
    a = fee[i].astype(int)
    maximum = a.sum(1).max()
    z = np.arange(maximum + 2, dtype=float)
    mass = np.diff(z**0.1)
    old = np.diff(z**0.2)
    pair = fftconvolve(mass, mass)[: maximum + 1]
    assert pair.min() > 0
    rank = np.zeros((3, len(i)))
    amount = np.zeros_like(rank)
    gain = np.zeros_like(rank)
    r, f, s, h, v = a.T
    A = f + s
    B = h + v
    for j, (room, first, last) in enumerate(zip(r, A, B, strict=True)):
        k = np.arange(-(room // 12), min(first // 5, last // 7) + 1)
        R = room + 12 * k
        F = first - 5 * k
        W = last - 7 * k
        p = mass[R] * pair[F] * pair[W]
        q = mass[R] * old[F] * old[W]
        p /= p.sum()
        q /= q.sum()
        t = room // 12
        assert k[t] == 0
        rank[0, j] = 0.5 * (p[:t].sum() - p[t + 1 :].sum())
        amount[0, j] = room - p @ R
        gain[0, j] = np.log(p[t] / q[t])
    summary = {}
    for j, (total, seen) in enumerate(((A, f), (B, h)), 1):
        for m in np.unique(total):
            idx = total == m
            p = mass[: m + 1] * mass[m::-1] / pair[m]
            np.testing.assert_allclose(
                [p.sum(), p @ np.arange(m + 1)], [1.0, m / 2], atol=1.0e-7, rtol=1.0e-10
            )
            values = seen[idx]
            u = p.cumsum() - 0.5 * p
            np.testing.assert_allclose(u + u[::-1], 1.0, atol=1.0e-9, rtol=0)
            rank[j, idx] = u[values] - 0.5
            amount[j, idx] = values - m / 2
            if m > 0:
                lo, hi = np.clip((np.stack([values, values]) + np.array([[-0.5], [0.5]])) / m, 0, 1)
                beta = betainc(0.1, 0.1, hi) - betainc(0.1, 0.1, lo)
                gain[j, idx] = np.log(p[values] / beta)
        for part, use in (("train", i < n), ("test", i >= n)):
            target = use & (total > 0)
            m = total[target]
            summary.setdefault(part, {})[("food", "spa")[j - 1]] = dict(
                eligible=len(m),
                actual_zero=float(np.mean(seen[target] == 0)),
                beta_zero=float(betainc(0.1, 0.1, 0.5 / m).mean()),
                discrete_zero=float(np.mean(mass[m] / pair[m])),
            )
    for part, use in (("train", i < n), ("test", i >= n)):
        summary[part]["log_gain_by_coordinate"] = gain[:, use].sum(1).round(5).tolist()
    design = np.zeros((len(x), 6))
    design[i] = np.vstack([rank, amount / 1000]).T
    assert np.isfinite(design).all()
    return design, i[i < n], summary


def run():
    x, y, g, ids = ac.cv.b.load_manifest()
    n = len(y)
    D, i, summary = features(x, n)
    f, final, _, sha = ac.sc.inputs(y, g, ids)
    cols = (range(6), range(3), range(3, 6), [0, 3], [1, 2, 4, 5])
    views = [np.broadcast_to(D[:n, k], (3, n, len(k))) for k in cols]
    panels = []
    models = {}
    for count in (6, 12):
        panel, models[count] = ac.sc.predict(y, g, f, final, views, count)
        outside = ~np.isin(np.arange(n), i)
        equal(panel[1][:, outside] >= 0.5, np.tile(panel[0][outside] >= 0.5, (len(NAMES), 1)))
        panels.append(panel)
    paid = ac.cv.at.profiles(x, g)[0][:n] < 4
    stats, passed = ac.ct.summarize(y, g, final, panels, paid, NAMES)
    votes = ac.unanimous(y, g, ids, f, panels, NAMES)
    main = votes[NAMES[0]]
    keep = passed and min(np.subtract(main["repaired"], main["broken"])) > 0
    report = dict(
        protocol=PROTOCOL,
        sources=sha,
        order=["room", "food", "spa"],
        visible=summary,
        estimates=models,
        results=stats,
        consensus=votes,
        advance=bool(keep),
        limits="Approximation conditional on integer totals; sub-unit variation of the total prior is omitted. The service score and feature groups were developed on the same data.",
    )
    (ac.cv.REPORT / "conditional_allocation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(stats["both"]["net_by_split"], main, keep, flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
