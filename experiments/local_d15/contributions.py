"""Decompose the paired full-stack change, keeping the query order out of every component."""

import json
from math import comb
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import base_average as ba
from experiments.local_d15 import curve as cv

NAMES = ("global_pair", "regional", "earth_paid", "calibration", "price")
COUNT = 1 << len(NAMES)


def adjustments(x, y, g, ids, f, raw, ref, sleep):
    stages, coefficients = ba.booking3_eval.stages(x, y, g, ids, f, *raw)
    for key in ("global_pair", "blend", "ranked", "payer_age"):
        np.testing.assert_allclose(stages[key], ref[key], atol=1e-10, rtol=0)
    early = ba.odds(stages["mars"]) - ba.odds(stages["ranked"])
    peer = np.array([u["sleeper"] for u in coefficients])[f] * sleep
    tail = ba.odds(ref["food_density"]) - ba.odds(stages["peer_sleep"])
    return early, peer, tail


def combinations(x, y, g, ids, f, cell, bases, price, refs):
    n = len(y)
    paid = cell[:n] < 2
    fixed = (ba.cryosleep.groups(x, g)[0] | ba.europa_position.design(x, g)[1])[:n]
    rows, _, _, fields = ba.peer_sleep.design(x, g)
    sleep = np.zeros(len(g), bool)
    sleep[rows] = np.isin(2 * (fields[rows, 0] - 2) + fields[rows, 3], ba.peer_sleep.PAIR)
    deltas = [
        adjustments(x, y, g, ids, fold, bases[j], refs[j], sleep[:n]) for j, fold in enumerate((f % 3, f))
    ]
    out = []
    for m in range(COUNT):
        i, j, h, a, b = [(m >> k) & 1 for k in range(5)]
        raw = [bases[i, 0], bases[j, 1], bases[h, 2]]
        pair = (raw[0] + raw[1]) / 2
        ranked = np.where(paid, (raw[2] + pair) / 2, pair)
        food = ba.score(raw, deltas[a], refs[a]["food_density"], paid, fixed)
        if m in (0, COUNT - 1):
            np.testing.assert_allclose(food, refs[a]["food_density"], atol=1e-10, rtol=0)
            cv.equal(food >= 0.5, refs[a]["food_density"] >= 0.5)
        out.append(cv.upgrade(dict(ranked=ranked, food_density=food), raw, price[b]))
    out = np.asarray(out)
    assert np.all((out > 0) & (out < 1))
    return out


def contributions(out, y):
    values = np.stack([((out >= 0.5) == y).astype(float), np.log(np.where(y, out, 1 - out))], axis=1)
    n = len(NAMES)
    phi = np.zeros((n, 2, len(y)))
    for i in range(n):
        bit = 1 << i
        for m in range(COUNT):
            if m & bit:
                continue
            phi[i] += (values[m | bit] - values[m]) / (n * comb(n - 1, m.bit_count()))
    np.testing.assert_allclose(phi.sum(axis=0), values[-1] - values[0], atol=1e-12, rtol=0)
    return values, phi


def interval(g, phi):
    _, idx = np.unique(g, return_inverse=True)
    matrix = np.array([np.bincount(idx, weights=row) for row in phi.reshape(-1, len(g))]).T
    rng = np.random.default_rng(20270127)
    n = len(matrix)
    draws = []
    for _ in range(100):
        picks = rng.integers(0, n, (100, n)) + n * np.arange(100)[:, None]
        counts = np.bincount(picks.ravel(), minlength=100 * n).reshape(100, n)
        draws.append(counts @ matrix)
    bounds = np.quantile(np.vstack(draws), [0.025, 0.975], axis=0)
    return np.column_stack([matrix.sum(0), bounds.T]).reshape(len(phi), 2, 3).round(4)


def run():
    x, y, g, ids, base = cv.at.inputs()
    n = len(y)
    f = cv.folds(g, n)
    cell = cv.at.profiles(x, g)[0]
    path = cv.OUT / "replay.npz"
    total = json.loads((cv.REPORT / "sixfold.json").read_text())
    assert cv.b.sha256(path) == total["sha256"]
    old = cv.b.output_dir(False, False, seed=cv.SEED) / "replay.npz"
    with np.load(old) as a, np.load(path) as b:
        for z, fold in [(a, f % 3), (b, f)]:
            cv.equal(z["ids"], ids[:n])
            cv.equal(z["fold"], fold)
        refs = [{key: z[key] for key in cv.replay.CHECKPOINTS} for z in (a, b)]
        expected = np.stack([base[cv.up.PANELS.index("new")], b["upward_prices"]])
        retained = b["retained"]
        out = combinations(x, y, g, ids, f, cell, b["bases"], b["price"], refs)
    np.testing.assert_allclose(out[[0, -1]], expected, atol=1e-10, rtol=0)
    cv.equal(out[[0, -1]] >= 0.5, expected >= 0.5)
    values, phi = contributions(out, y)
    gains = (values[-1] - values[0]).sum(axis=1)
    np.testing.assert_allclose(gains, [total["net"][0], total["log_gain"][0]], atol=0.00051, rtol=0)
    bounds = interval(g[:n], phi)
    groups = {}
    for name, mask in [
        ("all", np.ones(n, bool)),
        ("earth_no_positive", cell[:n] == 4),
        ("under_half", retained < 1024),
        ("at_least_half", retained >= 1024),
    ]:
        score = phi[:, :, mask].sum(axis=2)
        groups[name] = dict(
            n=int(mask.sum()), components=score.round(4).tolist(), total=score.sum(axis=0).round(4).tolist()
        )
    report = dict(
        protocol="2ba0e16b",
        source_sha256=total["sha256"],
        endpoint_max_error=float(np.max(abs(out[[0, -1]] - expected))),
        components=NAMES,
        metrics=("net", "log_gain"),
        interval_order=("total", "lower", "upper"),
        intervals=bounds.tolist(),
        groups=groups,
        combinations="Row m swaps component i to six folds when bit i of m is 1. Columns are correct count and total log likelihood.",
        values=values.sum(axis=2).round(8).tolist(),
        limits="Paired diagnostic on reused outcomes, at fixed predictions. Grouping on region overlap is descriptive. No combination chosen by its score.",
    )
    print("intervals", bounds, "groups", groups, flush=True)
    (cv.REPORT / "contributions.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
