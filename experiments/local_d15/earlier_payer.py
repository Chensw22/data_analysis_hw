"""One-sided registration indicators and training-order transfer between sizes."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15.adult_order import at, companion_sleep, interleave, REPORT

ARMS = ("earlier_paid", "later_paid", "same_earlier", "earlier_adult", "earlier_zero", "either_paid")
REPEATS = 999


def inputs(x, g, ids, n):
    rows, i, j, names, _, size = companion_sleep.design(x, ids, g)
    pos = np.array([int(v.split("_")[1]) - 1 for v in ids])
    both = (names[i] >= 0) & (names[j] >= 0)
    i, j = i[both], j[both]
    adult = x.Age.to_numpy(float)[j] >= 18
    paid = at.profiles(x, g)[0][j] < 4
    diff = names[i] != names[j]
    reverse = pos[i] > pos[j]
    ix = np.searchsorted(rows, i)
    at.up.equal(rows[ix], i)
    real = np.zeros((len(ARMS), len(rows)), bool)
    real[0, ix[diff & paid & reverse]] = True
    real[1, ix[diff & paid & ~reverse]] = True
    real[2, ix[~diff & paid & reverse]] = True
    real[3, ix[diff & adult & reverse]] = True
    real[4, ix[diff & ~paid & reverse]] = True
    real[5] = real[0] | real[1]
    k = rows < n
    nt = k.sum()
    assert k[:nt].all() and not k[nt:].any()
    stats = {}
    for name, flag in zip(ARMS, real, strict=True):
        stats[name] = [int(flag[k].sum()), int(flag[~k].sum())]
    assert stats["earlier_paid"][0] == 79
    print("train and test", stats)
    control = np.tile(real[:, k], (REPEATS, 1, 1))
    control[:, [0, 1, 3, 4]] = False
    active = (i < n) & diff
    table = interleave(g[:n], pos[:n], names[:n], np.unique(g[i[active]]), seed=20270210, count=REPEATS)
    for h in np.where(active)[0]:
        earlier = table[:, j[h]] < table[:, i[h]]
        if paid[h]:
            control[:, 0, ix[h]] |= earlier
            control[:, 1, ix[h]] |= ~earlier
        else:
            control[:, 4, ix[h]] |= earlier
        if adult[h]:
            control[:, 3, ix[h]] |= earlier
    at.up.equal(control[:, 0] | control[:, 1], control[:, 5])
    return rows[k], np.concatenate((real[None, :, k], control)), size[rows[k]] <= 3, stats


def panel(x, y, g, ids, base, key, rows, z, small):
    loc = np.full(len(y), -1)
    loc[rows] = np.arange(len(rows))
    p = base[rows]
    target = y[rows]
    f = z.reshape(-1, len(rows))
    totals = np.zeros((len(f), 2))
    adjusted = np.full((len(ARMS) + 1, len(rows)), np.nan)
    slopes = []
    for t, q, teacher in at.blocks(x, y, g, ids, key):
        k = loc[t] >= 0
        a, b = loc[t[k]], loc[q[loc[q] >= 0]]
        v = teacher[k]
        gain = target[a] - v
        info = v * (1 - v)

        def fit(train):
            mask = f[0, a] & train
            return gain[mask].sum() / (16 + info[mask].sum())

        from_small, from_large = fit(small[a]), fit(~small[a])
        coef = np.empty(len(f))
        for start in range(0, len(f), 500):
            h = slice(start, start + 500)
            design = f[h][:, a].astype(float)
            coef[h] = (design @ gain) / (16 + design @ info)
        slopes.append([float(coef[0]), float(from_small), float(from_large)])
        assert abs(coef[0] - fit(True)) < 1e-12
        for start in range(0, len(f), 500):
            h = slice(start, start + 500)
            delta = f[h][:, b] * coef[h, None]
            before = p[b]
            out = np.where(delta == 0, before, expit(logit(before) + delta))
            hit = (out >= 0.5) == target[b]
            totals[h, 0] += hit.sum(1) - ((before >= 0.5) == target[b]).sum()
            totals[h, 1] += np.log(np.where(target[b], out / before, (1 - out) / (1 - before))).sum(1)
            if start == 0:
                adjusted[:-1, b] = out[: len(ARMS)]
        swap = np.where(small[b], from_large, from_small)
        adjusted[-1, b] = np.where(f[0, b], expit(logit(p[b]) + swap), p[b])
    assert np.isfinite(adjusted).all()
    return (p, adjusted), totals.reshape(-1, len(ARMS), 2), np.round(slopes, 5).tolist()


def run():
    x, y, g, ids, base = at.inputs()
    rows, z, small, counts = inputs(x, g, ids, len(y))
    preds, control, slopes = zip(
        *(panel(x, y, g, ids, p, key, rows, z, small) for key, p in zip(at.up.PANELS, base, strict=True))
    )
    assess = at.up.sleep_propensity.assess
    metrics, ok = assess(y[rows], g[rows], preds, (*ARMS, "cross"))
    support = {}
    for name, mask in (("two_three", small), ("four_plus", ~small)):
        parts = [(p[mask], q[[0, -1]][:, mask]) for p, q in preds]
        support[name] = assess(y[rows[mask]], g[rows[mask]], parts, ("main", "cross"))[0]
        print(name, int(z[0, 0, mask].sum()))
    totals = np.mean(control, axis=0)
    at.up.equal(totals[0, :, 0].round(3), [metrics[k]["net"][0] for k in ARMS])
    at.up.equal(totals[0, :, 1].round(3), [metrics[k]["log_gain"][0] for k in ARMS])
    tails = (totals.max(1) >= totals[0, 0] - 1.0e-8).mean(0)
    single = (totals[:, 0] >= totals[0, 0] - 1.0e-8).mean(0)
    passed = (
        ok
        and (tails <= 0.05).all()
        and all(v["cross"][m][0] > 0 for v in support.values() for m in ("net", "log_gain"))
    )
    result = dict(
        protocol="29551380",
        panels=at.up.PANELS,
        order=["mean", "lower", "upper"],
        train_test=counts,
        metrics=metrics,
        by_size=support,
        coefficients=dict(columns=["all", "from_small", "from_large"], by_panel=slopes),
        permutation=dict(
            n=REPEATS, order=["net", "log_gain"], single=single.tolist(), max_tail=tails.tolist()
        ),
        advance=bool(passed),
        limits="Exploratory. Maximum over six contrasts omits prior searches. Only calibration coefficients cross booking sizes. Repeated panels share outcomes.",
    )
    print("tails", single, tails, "advance", passed, flush=True)
    (REPORT / "earlier_payer.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
