"""Factorial audit of the last three operations and a joint price-gate smoothing test."""

import json
from itertools import permutations

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import threshold_audit as ta
from experiments.local_d15.full_roster import cv, sc, ss, tw, CACHE

NAMES = ("uniform", "independent", "no_food", "no_price")
FACTORS = ("prices", "neighbors", "bills")
MEASURES = ("boundary_jump", "correct", "uniform_correct", "log_likelihood")


def predict(z, shift, bills, raw, price):
    original = z["food_density"]
    p = np.where(shift == 0, original, expit(logit(original) + shift))
    bank = np.stack([raw[0], raw[1], z["ranked"], p])
    assert np.isfinite(bank).all()
    above = np.isfinite(price)
    assert np.all(price[above] >= 0.6)
    gate = np.clip((0.55 - bank) / 0.10, 0, 1)
    weights = np.stack((gate.min(0), gate.prod(0), bank[:3].max(0) < 0.5, np.zeros(len(p))))

    def mix(a):
        return np.where(np.isfinite(bills), 0.75 * a + 0.25 * bills, a)

    soft = mix(p + weights * (np.where(above, price, p) - p))
    variants = []
    for k in range(8):
        a = p if k & 2 else original
        if k & 1:
            a = cv.upgrade(dict(food_density=a, ranked=z["ranked"]), raw, price)
        variants.append(mix(a) if k & 4 else a)
    panels = np.stack(variants)
    cv.equal(soft[-1], panels[6])
    return panels, soft


def load(args, fold, final):
    x, y, g, ids = args
    extra = ss.extras(*args, fold % 6)
    collected = []
    with np.load(cv.OUT / "replay.npz") as z:
        cv.equal(z["fold"], fold % 6)
        collected.append(predict(z, *extra, z["bases"][1], z["price"][1]))
        cv.equal(collected[0][0][1], z["upward_prices"])
    assert cv.b.sha256(CACHE) == json.loads((cv.REPORT / "full_roster.json").read_text())["sha256"]
    for n, path in ((12, tw.OUT / "replay.npz"), (0, CACHE)):
        with np.load(path) as z:
            cv.equal(z["ids"], ids[: len(y)] if n else ids[len(y) :])
            if n:
                cv.equal(z["fold"], fold)
            a, b = predict(z, z["shift"], z["bill_estimate"], z["bases"], z["price"])
            for i, key in zip([1, 5, 3, 7], ss.cn.NAMES, strict=True):
                np.testing.assert_allclose(a[i], z[key], atol=1e-12, rtol=0)
            collected.append((a, b))
    for (a, _), p in zip(collected[:2], final[1:], strict=True):
        np.testing.assert_allclose(a[-1], p, atol=1e-10, rtol=0)
        cv.equal(a[-1] >= 0.5, p >= 0.5)
    return collected


def decompose(panels, y, g):
    def metric(p):
        fit = ta.jump(p, y, g)
        w = np.clip((p - 0.45) / 0.1, 0, 1)
        return np.array(
            [
                np.mean(fit["jump"]),
                ((p >= 0.5) == y).sum(1).mean(),
                np.where(y, w, 1 - w).sum(1).mean(),
                np.log(np.where(y, p, 1 - p)).sum(1).mean(),
            ]
        )

    scores = np.stack([metric(p) for p in panels.transpose(1, 0, 2)])
    parts = np.zeros((3, 4))
    for order in permutations(range(3)):
        k = 0
        for j in order:
            i = k | (1 << j)
            parts[j] += (scores[i] - scores[k]) / 6
            k = i
    np.testing.assert_allclose(parts.sum(0), scores[7] - scores[0], atol=1e-8, rtol=0)
    return dict(
        columns=MEASURES,
        combinations=scores.round(6).tolist(),
        attribution=dict(zip(FACTORS, parts.round(6).tolist(), strict=True)),
    )


def run():
    args = cv.b.load_manifest()
    _, y, g, ids = args
    fold, final, _, hashes = sc.inputs(y, g, ids)
    train1, train2, (test, soft) = load(args, fold, final)
    panels = np.stack((train1[0], train2[0]))
    decomposition = decompose(panels, y, g[: len(y)])
    print("contributions", decomposition["attribution"])
    pairs = [(a[-1], b) for a, b in (train1, train2)]
    stats, ok = cv.up.sleep_propensity.assess(y, g, pairs, NAMES)
    wrong = ~((final[1:] >= 0.5) == y).any(0)
    cv.equal(wrong.sum(), 1140)
    for j, key in enumerate(NAMES):
        r = stats[key]
        p = np.stack([b[j] for a, b in pairs])
        good = (p >= 0.5) == y
        r.update(
            correct=good.sum(1).tolist(),
            common_rescued=(wrong & good).sum(1).tolist(),
            common_rescued_both=int((wrong & good.all(0)).sum()),
            jump=ta.jump(p, y, g[: len(y)])["average"],
            test_flips=int(((soft[j] >= 0.5) != (test[-1] >= 0.5)).sum()),
        )
        cv.equal(np.subtract(r["correct"], [7497, 7496]), np.subtract(r["fixed"], r["harmed"]))
        print(key, r["correct"], r["common_rescued_both"], r["test_flips"])
    report = dict(
        protocol="376e243b",
        sources=hashes,
        columns=FACTORS,
        decomposition=decomposition,
        results=stats,
        retain=bool(ok and min(np.subtract(stats["uniform"]["correct"], [7497, 7496])) > 0),
        limits="Conditional on existing predictions and development outcomes. Each model is trained without its evaluation orders. Test shifts count changed decisions, not accuracy. Bit values for prices, neighbors, and bills are 1, 2, 4.",
    )
    (cv.REPORT / "gate_effects.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
