"""Transfer continuous cabin-number residuals between two disjoint passenger groups."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15.full_roster import cv, sc

NAMES = ("starboard", "distance", "same_group", "port", "opposite")
PROTOCOL = "250552a7"


def inputs(x, g):
    assert "Transported" not in x
    cell = cv.b.profiles(x, g)[0]
    select = x.Deck.isin(["F", "G"]).to_numpy() & ((cell < 3) | (cell == 4))
    right = select & x.Side.eq("S").fillna(False).to_numpy(bool)
    left = select & x.Side.eq("P").fillna(False).to_numpy(bool)
    number = x.CabinNumber.to_numpy(float)
    assert np.isfinite(number[select]).all() and np.array_equal(select, right | left)
    return cell < 3, right, left, number


def kernel(source, query, observed, pred):
    var = pred * (1 - pred)
    weight = np.exp(-0.5 * ((query[:, None] - source) / 150) ** 2)
    weight -= (weight @ var / var.sum())[:, None]
    np.testing.assert_allclose(weight @ var, 0, rtol=0, atol=1e-10)
    return weight @ (observed - pred) / (16 + weight**2 @ var)


def panel(data, y, g, f, final, count):
    paid, right, left, num = data
    step = np.zeros((len(NAMES), len(y)))
    radius = abs(num - 950)
    for k in range(count):
        fit = np.flatnonzero((f % 3 == k % 3) & (f % count != k))
        query = np.flatnonzero(f % count == k)
        assert not np.intersect1d(g[fit], g[query]).size
        level = (f[fit] % 6 == k % 6).astype(int)
        for j, m in enumerate((3, 6)):
            rows = fit[level == j]
            if len(rows):
                assert m < count and (f[rows] % m == k % m).all() and (f[query] % m == k % m).all()
        p = final[level, fit]
        for j, (side, coords, same) in enumerate(
            ((right, num, False), (right, radius, False), (right, num, True), (left, num, False))
        ):
            for payer in (False, True):
                idx = side[fit] & (paid[fit] == payer)
                q = query[side[query] & (paid[query] == (payer if same else not payer))]
                assert idx.any()
                step[j, q] = kernel(coords[fit[idx]], coords[q], y[fit[idx]], p[idx])
    step[-1] = -step[0]
    before = final[1 if count == 6 else 2]
    after = np.where(step == 0, before, expit(logit(before) + step))
    return before, after


def summarize(y, g, final, parts, paid, names=NAMES):
    assess = cv.up.sleep_propensity.assess
    stats, first = assess(y, g, parts, names)
    blocks, second = assess(y, (g - 1) // 128, parts, names)
    correct = (final[1:] >= 0.5) == y
    for j, key in enumerate(names):
        right = (np.stack([p[j] for _, p in parts]) >= 0.5) == y
        delta = right.astype(int) - correct
        a = stats[key]
        for name in ("net", "log_gain"):
            a["block_" + name] = blocks[key][name]
            assert a[name][0] == a["block_" + name][0]
        a.update(
            net_by_split=delta.sum(1).tolist(),
            rescued=right[:, ~correct.any(0)].sum(1).tolist(),
            lost=(~right[:, correct.all(0)]).sum(1).tolist(),
            paid=delta[:, paid].sum(1).tolist(),
            unpaid=delta[:, ~paid].sum(1).tolist(),
        )
        print(key, a["net_by_split"], a["paid"], a["unpaid"], flush=True)
    a = stats[names[0]]
    passed = (
        first
        and second
        and min(a["net_by_split"]) > 0
        and min(a["by_split_log_gain"]) > 0
        and min(np.subtract(a["rescued"], a["lost"])) > 0
    )
    return stats, bool(passed)


def run():
    x, y, g, ids = cv.b.load_manifest()
    n = len(y)
    f, final, _, hashes = sc.inputs(y, g, ids)
    data = inputs(x, g)
    paid, right, left, num = data
    grouped = {}
    for key, mask in (("starboard", right), ("port", left)):
        grouped[key] = {}
        for name, z in (("paid", mask & paid), ("unpaid", mask & ~paid)):
            grouped[key][name] = [int(z[:n].sum()), int(z[n:].sum())]
    parts = [panel(data, y, g, f, final, m) for m in (6, 12)]
    stats, passed = summarize(y, g, final, parts, paid[:n])
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        group_order=["train", "test"],
        coverage=grouped,
        width=150,
        ridge=16,
        stats=stats,
        advance=passed,
        limits="Development data. The residual pattern was noticed while inspecting bands of absolute cabin numbers and distances to cabin 950.",
    )
    (cv.REPORT / "cabin_transfer.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
