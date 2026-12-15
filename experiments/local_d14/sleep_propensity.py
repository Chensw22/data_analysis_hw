"""Do companions change the probability of sleeping on G, and does this help predict transport?"""

import json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import booking3, calibration_average, late_transfer, signed_tariff
from experiments.local_d14.roster_contrasts import REPORT, FEES, profiles

SEED = 20270128


def design(x, g):
    assert "Transported" not in x
    count = np.bincount(g)[g]
    np.testing.assert_array_equal(count, x.BookingSize)
    asleep = x.CryoSleep.eq("True").fillna(False).to_numpy(bool)
    awake = x.CryoSleep.eq("False").fillna(False).to_numpy(bool)
    lane = x.Deck.eq("G").fillna(False).to_numpy(bool)

    def cat(name):
        return pd.get_dummies(x[name].fillna("?"), dtype=float).to_numpy()

    a = x.Age.to_numpy(float)
    age = np.eye(8)[np.where(np.isnan(a), 7, np.digitize(a, [1, 5, 13, 18, 25, 45]))]
    basic = np.c_[
        age,
        np.nan_to_num(a, nan=-1),
        cat("Destination"),
        cat("VIP"),
        cat("Side"),
        x.CabinNumber.fillna(-1),
        count,
    ]
    fees = x[FEES].to_numpy(float)
    items = np.c_[
        age,
        cat("Destination"),
        cat("Deck"),
        asleep,
        awake,
        (fees > 0),
        np.nansum(fees, axis=1) > 0,
        np.nan_to_num(fees),
    ]
    peers = np.stack([np.bincount(g, weights=u)[g] - u for u in items.T], axis=1)
    assert (peers >= 0).all() and not peers[count == 1].any()
    base = np.flatnonzero(lane & (asleep | awake))
    return basic, np.c_[basic, peers], base, asleep


def auxiliary(g, base, asleep, tables):
    orders, idx = np.unique(g, return_inverse=True)
    assignment = (np.random.default_rng(SEED).permutation(len(orders)) % 5)[idx]
    logits = np.full((2, len(g)), np.nan)
    for k in range(5):
        t = base[assignment[base] != k]
        q = base[assignment[base] == k]
        assert not np.intersect1d(g[t], g[q]).size
        for j, tab in enumerate(tables):
            cb = CatBoostClassifier(
                depth=4,
                iterations=160,
                learning_rate=0.045,
                l2_leaf_reg=5,
                thread_count=1,
                random_seed=SEED,
                allow_writing_files=False,
                verbose=False,
            )
            cb.fit(tab[t], asleep[t].astype(int))
            logits[j, q] = cb.predict(tab[q], prediction_type="RawFormulaVal", thread_count=1)
    assert np.isfinite(logits[:, base]).all()
    results = {}
    for name, i in [("all", base), ("party", base[np.bincount(g)[g[base]] > 1])]:
        gains = np.log(expit(logits[:, i] * np.where(asleep[i], 1, -1)))
        results[name] = dict(
            n=len(i),
            log_gain=round(float((gains[1] - gains[0]).sum()), 4),
            correct=((logits[:, i] >= 0) == asleep[i]).sum(1).tolist(),
            by_fold=np.bincount(assignment[i], weights=gains[1] - gains[0]).round(3).tolist(),
        )
    return logits, results


def contrasts(x, g):
    s, h, r, sleep = design(x, g)
    ell, aux = auxiliary(g, r, sleep, (s, h))
    size = np.bincount(g)[g]
    z = np.zeros(len(g))
    eligible = r[(profiles(x, g)[0][r] == 4) & (size[r] > 1)]
    z[eligible] = np.clip(ell[1, eligible] - ell[0, eligible], -2, 2)

    def split(v):
        return np.c_[v * sleep, v * ~sleep]

    a = x.Age.fillna(-1).to_numpy()
    bins = np.digitize(a, [0, 5, 13, 18, 25, 45]) * 4 + np.minimum(size, 4)
    rng = np.random.default_rng(SEED + 1)
    placebo = np.zeros(len(g))
    for key in np.unique(bins[eligible]):
        i = eligible[bins[eligible] == key]
        pool = np.broadcast_to(i, (len(i), len(i)))
        keep = g[i, None] != g[i]
        assert keep.any(1).all()
        j = np.where(keep, rng.random(pool.shape), -1).argmax(1)
        placebo[i] = z[i[j]]
    share = np.zeros(len(g))
    share[eligible] = ((np.bincount(g, weights=sleep)[g] - sleep)[eligible]) / (size[eligible] - 1)
    baseline = np.zeros(len(g))
    baseline[eligible] = ell[0, eligible].clip(-2, 2)
    return (
        dict(
            main=split(z), shared=z[:, None], share=split(share), basic=split(baseline), random=split(placebo)
        ),
        aux,
        eligible,
    )


def panel(key, x, y, g, ids, designs):
    f, p, _ = late_transfer.inputs(key, ids, g, len(y))
    pred = np.full((len(designs), len(y)), np.nan)
    beta = []
    for k, (t, q, teacher) in enumerate(signed_tariff.teachers(key, x, y, g, ids, f)):
        np.testing.assert_array_equal(np.flatnonzero(f == k), q)
        np.testing.assert_array_equal(np.flatnonzero(f != k), t)
        assert not np.intersect1d(g[t], g[q]).size
        for j, z in enumerate(designs.values()):
            u = z[t]
            b = np.linalg.solve(
                16 * np.eye(u.shape[1]) + u.T @ (u * (teacher * (1 - teacher))[:, None]),
                u.T @ (y[t] - teacher),
            )
            d = z[q] @ b
            pred[j, q] = np.where(d == 0, p[q], expit(logit(p[q]) + d))
            if j == 0:
                beta.append(b.round(5).tolist())
    assert np.isfinite(pred).all()
    return p, pred, beta


def assess(y, g, parts, names):
    p = np.stack([a[0] for a in parts])
    arms = np.stack([a[1] for a in parts], axis=1)
    metrics = calibration_average.uncertainty(g[: len(y)], y, p, arms)
    results = {}
    for name, pred, (net, ll) in zip(names, arms, metrics, strict=True):
        before = (p >= 0.5) == y
        after = (pred >= 0.5) == y
        results[name] = dict(
            net=net.tolist(),
            log_gain=ll.tolist(),
            fixed=(after & ~before).sum(1).tolist(),
            harmed=(before & ~after).sum(1).tolist(),
            by_split_log_gain=np.log(np.where(y, pred, 1 - pred) / np.where(y, p, 1 - p)).sum(1).round(4).tolist(),
        )
        print(name, net, ll)
    return results, bool((metrics[0, :, 1] > 0).all())


def run():
    x, y, g, ids = booking3.load_manifest()
    designs, aux, rows = contrasts(x, g)
    print(aux, flush=True)
    parts = [panel(k, x, y, g, ids, designs) for k in late_transfer.PANELS]
    results, ok = assess(y, g, parts, designs)
    result = dict(
        protocol="a6142f12",
        panels=late_transfer.PANELS,
        eligible=dict(train=int((rows < len(y)).sum()), test=int((rows >= len(y)).sum())),
        auxiliary=aux,
        order=["mean", "lower", "upper"],
        main_slopes=[a[2] for a in parts],
        results=results,
        advance=ok and aux["party"]["log_gain"] > 0,
        limits="Auxiliary folds use visible fields from the full roster, no transport labels. Transport folds share outcomes. Group-level residuals inspected before this test.",
    )
    (REPORT / "sleep_propensity.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
