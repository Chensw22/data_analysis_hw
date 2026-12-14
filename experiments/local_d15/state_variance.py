"""Separate the uncertainty within a fare state from the uncertainty about which state applies."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import excluded_price
from experiments.local_d15 import linear_location as lin
from experiments.local_d15.linear_location import cv

ARMS = ("within", "between", "fixed", "agree", "native")


def variants(base, a, b, w):
    p = (1 - w) * a + w * b
    total = p * (1 - p)
    between = w * (1 - w) * (b - a) ** 2
    np.testing.assert_allclose(total, between + (1 - w) * a * (1 - a) + w * b * (1 - b), atol=1e-14)
    r = np.divide(between, total, out=np.zeros_like(p), where=total > 1e-14).clip(0, 1)
    weight = np.stack(
        [(1 - r) / 2, r / 2, np.full_like(w, 0.25), 0.5 * ((a >= 0.5) == (b >= 0.5)), np.ones_like(w)]
    )
    return (1 - weight) * base + weight * p.clip(1e-9, 1 - 1e-9), r


def forecast(i, arrays, f, y, g):
    dest = np.full((3, len(i)), np.nan)
    blank = np.empty(0, int)
    for k in np.unique(f):
        t, q = np.flatnonzero(f[i] != k), np.flatnonzero(f[i] == k)
        assert not np.intersect1d(g[i[t]], g[i[q]]).size
        dest[:, q] = lin.components(t, q, blank, arrays, y[i[t]], y[blank], "separate")[:3]
    assert np.isfinite(dest).all()
    return dest


def compare(groups, y, base, arms):
    compare = cv.up.sleep_propensity.calibration_average.uncertainty
    out = {}
    for key, index in groups.items():
        delta = compare(index, y, base, arms)
        fixed = compare(index, y, arms[2], arms[:1])
        out[key] = dict(zip((*ARMS, "within_vs_fixed"), np.concatenate((delta, fixed)).tolist(), strict=True))
    return out


def run():
    x, y, g, ids, probs = cv.at.inputs()
    pay, _, arrays = lin.design(x, g, ids)
    i = pay[pay < len(y)]
    groups = dict(order=g[i], price=np.floor(excluded_price.bands(x)[i]).astype(int))
    ref = json.loads((cv.REPORT / "linear_location.json").read_text())["totals"]
    totals, before, after, frac = {}, [], [], []
    for key, f, p in lin.panels(y, g, ids, probs):
        mix, r = variants(p[i], *forecast(i, arrays, f, y, g))
        hit = (mix >= 0.5) == y[i]
        old = (p[i] >= 0.5) == y[i]
        assert hit[-1].sum() == ref[key]["native"][1] and hit[2].sum() == ref[key]["mixed"][1]
        count = ((p >= 0.5) == y).sum()
        totals[key] = dict(
            base=int(count),
            correct=(count - old.sum() + hit.sum(1)).tolist(),
            fixed=(hit & ~old).sum(1).tolist(),
            harmed=(~hit & old).sum(1).tolist(),
        )
        print(key, totals[key]["correct"], flush=True)
        before.append(p[i])
        after.append(mix)
        frac.append(r)
    base, arms = np.stack(before), np.stack(after, axis=1)
    earlier, last = (compare(groups, y[i], base[k], arms[:, k]) for k in (slice(None, -1), slice(-1, None)))
    old, new = (base >= 0.5) == y[i], (arms >= 0.5) == y[i]
    wrong, right = ~old.any(0), old.all(0)
    stable = dict(
        original_wrong=int(wrong.sum()),
        original_right=int(right.sum()),
        fixed_all=(wrong & new.all(1)).sum(1).tolist(),
        harmed_all=(right & ~new.any(1)).sum(1).tolist(),
        remaining_wrong=(~new.any(1)).sum(1).tolist(),
    )
    advance = all(np.all(np.array(z["within"])[:, 1] > 0) for z in earlier.values()) and all(
        np.all(np.array(part["order"]["within_vs_fixed"])[:, 0] > 0) for part in (earlier, last)
    )
    for key in ARMS + ("within_vs_fixed",):
        print(key, earlier["order"][key], last["order"][key])
    print(stable)
    result = dict(
        protocol="1fb64f7d",
        arms=ARMS,
        totals=totals,
        stable=stable,
        between_fraction=np.mean(frac, axis=1).round(5).tolist(),
        metrics=["net", "log_gain"],
        columns=["mean", "lower", "upper"],
        previous=earlier,
        sixfold=last,
        advance=advance,
        limits="Development splits overlap. Bootstrap intervals condition on the fitted predictions and exclude search.",
    )
    (cv.REPORT / "state_variance.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
