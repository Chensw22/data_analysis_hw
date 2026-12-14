"""Audit strong opposing calls, repeating both paid models on every fitted training subset."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import price_confirmation as pc
from experiments.local_d15.price_confirmation import cv

NAMES = ("both", "up", "down", "loose", "strict")


def corrections(p, z):
    lo, hi = z.min(axis=-2), z.max(axis=-2)
    old = p >= 0.5
    alt = 0.5 * (p + np.where(old, hi, lo))

    def take(level):
        use = np.where(old, hi <= 1 - level, lo >= level) & ((alt >= 0.5) != old)
        return np.where(use, alt, p)

    main = take(0.9)
    return np.stack([main, np.where(old, p, main), np.where(old, main, p), take(0.8), take(0.95)])


def summarize(parts, y, g, prices):
    before = np.stack([a for a, _ in parts])
    after = np.stack([b for _, b in parts], axis=1)
    calc = cv.up.sleep_propensity.calibration_average.uncertainty
    contact = calc(g, y, before, after)
    amount = calc(prices, y, before, after)
    out = {}
    old = (before >= 0.5) == y
    for name, v, order, price in zip(NAMES, after, contact, amount, strict=True):
        now = (v >= 0.5) == y
        correct = now & ~old
        harms = ~now & old
        item = dict(
            by_order=order.tolist(),
            by_price=price.tolist(),
            fixed=correct.sum(1).tolist(),
            harmed=harms.sum(1).tolist(),
        )
        out[name] = item
        print(name, order, price[:, 1], flush=True)
    return out


def overlapping(parts, y):
    good = np.stack([(p >= 0.5) == y for p, v in parts])
    new = np.stack([(v[0] >= 0.5) == y for p, v in parts])
    fixed = (~good & new).sum(0)
    harmed = (good & ~new).sum(0)
    return dict(
        any=int(((fixed + harmed) > 0).sum()),
        only_fixed=int(((fixed > 0) & (harmed == 0)).sum()),
        only_harmed=int(((harmed > 0) & (fixed == 0)).sum()),
        mixed=int(((fixed > 0) & (harmed > 0)).sum()),
        repeated_fixed=int(((fixed >= 2) & (harmed == 0)).sum()),
        repeated_harmed=int(((harmed >= 2) & (fixed == 0)).sum()),
        unanimously_wrong_fixed=int((~good.any(0) & (fixed > 0)).sum()),
        unanimously_right_lost=int((good.all(0) & (harmed > 0)).sum()),
    )


def overlap(p, best, z):
    a = corrections(p, z) >= 0.5
    b = corrections(best, z) >= 0.5
    active = (a != (p >= 0.5)) & (b != (best >= 0.5)) & (a == b)
    return active, a != (p >= 0.5), b != (best >= 0.5)


def test(ids, n, idx, z, variants):
    with np.load(cv.up.CACHE / "upward_prices.npz") as data:
        cv.equal(data["ids"], ids)
        p = data["aligned"][idx]
    names, official = pc.four_choice.scored()
    cv.equal(names, ids[n:])
    b = official[idx - n]
    common, a, f = overlap(p, b, z)
    trials = overlap(p, b, np.stack(variants))[0][0]
    assert trials.shape == (26, len(idx))
    loc = np.flatnonzero(common[0])
    keep = trials[:, loc].sum(0)
    return dict(
        local=a.sum(1).tolist(),
        official=f.sum(1).tolist(),
        common=common.sum(1).tolist(),
        rows=ids[idx[loc]].tolist(),
        support=keep.tolist(),
        out_of=len(variants),
        directions=np.where(p[loc] < 0.5, "up", "down").tolist(),
    )


def run():
    x, y, g, ids, base = cv.at.inputs()
    pay, t, q, prices, forecast = pc.splitters(x, g, y, ids)
    i = pay[t]
    parts = []
    variants = []
    source = json.loads((cv.REPORT / "price_confirmation.json").read_text())
    for j, (key, f, score) in enumerate(pc.lin.panels(y, g, ids, base)):
        z = np.full((2, len(i)), np.nan)
        for k in np.unique(f):
            ask = t[f[i] == k]
            u, _ = forecast(t[f[i] != k], np.r_[ask, q])
            z[:, ask] = u[:, : len(ask)]
            variants.append(u[:, len(ask) :])
        assert np.isfinite(z).all()
        p = score[i]
        old = pc.mix(p, z)[0]
        total = (
            int(((score >= 0.5) == y).sum())
            + int(((old >= 0.5) == y[i]).sum())
            - int(((p >= 0.5) == y[i]).sum())
        )
        assert total == source["agreed_correct"][j]
        parts.append((p, corrections(p, z)))
    earlier = summarize(parts[:-1], y[i], g[i], prices[t])
    six = summarize(parts[-1:], y[i], g[i], prices[t])
    unique = overlapping(parts, y[i])
    eligible = test(ids, len(y), pay[q], forecast(t, q)[0], variants)
    passed = all(min(b[1] for b in earlier["both"][k]) > 0 for k in ("by_order", "by_price")) and all(
        b[0] > 0 for b in six["both"]["by_order"]
    )
    print(unique, eligible, passed, flush=True)
    info = dict(
        protocol="6b94f72f",
        names=NAMES,
        panels=(*cv.up.PANELS, "sixfold"),
        metrics=["net", "log_gain"],
        order=["mean", "lower", "upper"],
        previous=earlier,
        sixfold=six,
        distinct=unique,
        test=eligible,
        advance=passed,
        limits="Observed the prior five test disagreements before fixing this rule. Training perturbation counts are sensitivity checks, not independent replicates. The reference on the official test is not used in training.",
    )
    (cv.REPORT / "strong_confirmation.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
