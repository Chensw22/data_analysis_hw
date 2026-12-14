"""Measure whether the effect of sleep differs by age among children without charges."""

import json
from pathlib import Path
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import age_transfer as at

REPORT = Path(__file__).resolve().parents[2] / "reports/local_d15"
NAMES = ("interaction", "older", "young", "sleep", "age")


def design(x, g, n):
    assert "Transported" not in x
    age = x.Age.to_numpy(float)
    sleep = x.CryoSleep.map({"True": 1, "False": -1}).fillna(0).to_numpy(int)
    ok = (at.profiles(x, g)[0] == 4) & (age < 13) & (sleep != 0)
    i = np.flatnonzero(ok[:n])
    side = np.where(age[i] < 5, 1, -1)
    solo = x.BookingSize.to_numpy()[i] == 1
    state = sleep[i]
    z = np.stack([side * state, state * (side < 0), state * (side > 0), state, side])
    rng = np.random.default_rng(20270208)
    null = np.empty((999, len(i)), int)
    for k in (-1, 1):
        for alone in (False, True):
            j = np.flatnonzero((side == k) & (solo == alone))
            null[:, j] = k * state[j][rng.random((len(null), len(j))).argsort(1)]
            at.up.equal(null[:, j].sum(1), np.full(len(null), z[0, j].sum()))
    return i, np.vstack([z, null]).astype(float), int(ok[n:].sum())


def evaluate(x, y, g, ids, base, i, z, names=NAMES):
    target = y[i]
    parts = []
    slopes = []
    totals = np.zeros((len(z), 2))
    loc = np.full(len(y), -1)
    loc[i] = np.arange(len(i))
    for key, p in zip(at.up.PANELS, base[:, i], strict=True):
        out = np.full((len(z), len(i)), np.nan)
        for t, q, teacher in at.blocks(x, y, g, ids, key):
            tr = loc[t] >= 0
            a, b = loc[t[tr]], loc[q[loc[q] >= 0]]
            u = z[:, a]
            ref = teacher[tr]
            coeff = (u @ (target[a] - ref)) / (16 + u**2 @ (ref * (1 - ref)))
            slopes.append(coeff[: len(names)].round(5).tolist())
            shift = coeff[:, None] * z[:, b]
            assert np.isnan(out[:, b]).all()
            out[:, b] = np.where(shift == 0, p[b], expit(logit(p[b]) + shift))
        assert np.isfinite(out).all()
        totals[:, 0] += ((out >= 0.5) == target).sum(1) - ((p >= 0.5) == target).sum()
        totals[:, 1] += np.log(np.where(target, out / p, (1 - out) / (1 - p))).sum(1)
        parts.append((p, out[: len(names)]))
    metrics, positive = at.up.sleep_propensity.assess(target, g[i], parts, names)
    tail = (1 + (totals[len(names) :] >= totals[0] - 1.0e-8).sum(0)) / 1000
    actual = np.stack([v[0] for _, v in parts]) >= 0.5
    original = base[:, i] >= 0.5
    hit = target == actual
    old = target == original
    impact = dict(
        common_error_repaired=int((~old.any(0) & hit.any(0)).sum()),
        common_correct_harmed=int((old.all(0) & ~hit.all(0)).sum()),
        new_common_errors=int((~hit.any(0) & old.any(0)).sum()),
        orders_changed=int(len(np.unique(g[i[(actual != original).any(0)]]))),
    )
    print("tails", tail, "impact", impact, flush=True)
    result = dict(
        metrics=metrics,
        slopes=slopes,
        impact=impact,
        permutation=dict(controls=999, order=["net", "log_gain"], tail=tail.tolist()),
        advance=bool(positive and (tail <= 0.05).all()),
    )
    return result, parts


def run():
    x, y, g, ids, base = at.inputs()
    i, z, test = design(x, g, len(y))
    result, _ = evaluate(x, y, g, ids, base, i, z)
    meta = dict(
        protocol="79d24f7a",
        panels=at.up.PANELS,
        arms=NAMES,
        order=["mean", "lower", "upper"],
        train=len(i),
        test=test,
        limits="The age by sleep contrast was selected after examining grouped residuals. Repeats share labels. Permutations do not cover prior search.",
        **result,
    )
    REPORT.mkdir(exist_ok=True)
    (REPORT / "child_sleep.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
