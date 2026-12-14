"""Combine two fixed changes, testing the cabin increment conditional on bill predictions."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import restored_neighbors as rn, partial_charge as pc
from experiments.local_d15.linear_location import cv

NAMES = ("prices", "bills", "neighbors", "combined")


def combine(x, y, g, ids, base):
    n = len(y)
    data, bank, rows, service = pc.inputs(x, g)
    rows = rows[rows < n]
    pay = bank[bank < n]
    assert len(pay) == 3200 and len(rows) == 368 and not np.intersect1d(pay, rows).size
    _, totals, bills, unsupported = pc.forecasts(x, g, ids, y, base, data, bank, rows, service)
    assert unsupported == 0
    assert totals == json.loads((cv.REPORT / "partial_charge.json").read_text())["totals"]
    neighbors, checks = rn.forecasts(x, y, g, ids, base)
    archived = json.loads((cv.REPORT / "restored_neighbors.json").read_text())
    for key, value in json.loads(json.dumps(checks)).items():
        assert value == archived[key], key
    eligible = np.zeros(n, bool)
    eligible[np.r_[pay, rows]] = True
    panels = []
    for (p, b), (ref, adj) in zip(bills, neighbors, strict=True):
        cv.equal(p, ref)
        cv.equal(p[~eligible], b[0, ~eligible])
        both = b[0] + np.where(eligible, 0.75, 1.0) * (adj[0] - p)
        both[~eligible] = adj[0, ~eligible]
        # Back out the independently trained paid-model probabilities to check the combination.
        alt = 4 * b[0, eligible] - 3 * p[eligible]
        assert ((alt >= -1e-12) & (alt <= 1 + 1e-12)).all()
        check = adj[0].copy()
        check[eligible] = 0.75 * check[eligible] + 0.25 * alt
        np.testing.assert_allclose(both, check, rtol=0, atol=1e-15)
        cv.equal(both >= 0.5, check >= 0.5)
        panels.append(np.stack([p, b[0], adj[0], both]))
    return np.stack(panels, axis=1), eligible, list(totals)


def paired(y, groups, pred):
    score = cv.up.sleep_propensity.assess
    p, b, _, both = pred
    results = {}
    for name, old in (("increment", b), ("total", p)):
        parts = list(zip(old, both[:, None], strict=True))
        stats, _ = score(y, groups, parts, [name])
        result = stats[name]
        diff = ((both >= 0.5) == y).astype(float) - ((old >= 0.5) == y)
        by_group = np.bincount(groups, weights=diff.mean(0))
        result["net_without_best_group"] = round(float(by_group.sum() - by_group.max()), 4)
        results[name] = result
    return results


def run():
    x, y, g, ids, base = cv.at.inputs()
    predictions, eligible, panels = combine(x, y, g, ids, base)
    right = (predictions >= 0.5) == y
    orders, group = np.unique(g[: len(y)], return_inverse=True)
    assert np.all(np.diff(orders) > 0)
    blocks = group // 25
    results = {}
    for key, idx in (("previous", slice(None, -1)), ("sixfold", slice(-1, None))):
        results[key] = dict(
            orders=paired(y, group, predictions[:, idx]),
            blocks25=paired(y, blocks, predictions[:, idx]),
        )
    inc = [v["orders"]["increment"] for v in results.values()]
    passed = all(inc[0][m][1] > 0 and inc[1][m][0] > 0 for m in ("net", "log_gain"))
    p, b, a, c = right.astype(int)
    counts = right.sum(2)
    common = (~right.any(1)).sum(1)
    increment = c - b
    interaction = increment - (a - p)
    assert not interaction[:, ~eligible].any()
    report = dict(
        protocol="486af6c9",
        methods=NAMES,
        panels=panels,
        correct=counts.tolist(),
        common_errors=common.tolist(),
        increment_bills=increment[:, eligible].sum(1).tolist(),
        increment_others=increment[:, ~eligible].sum(1).tolist(),
        interaction=interaction.sum(1).tolist(),
        orders=len(orders),
        blocks=int(blocks.max() + 1),
        paired=results,
        metrics=["mean", "lower", "upper"],
        advance=bool(passed),
        limits="Both changes were studied on the same orders. Intervals resample fixed development predictions. The six-fold split refines an earlier three-fold split.",
    )
    print(counts, common, interaction.sum(1), passed, flush=True)
    (cv.REPORT / "combined_neighbors.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
