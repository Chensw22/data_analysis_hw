"""Estimate the price distribution on other bookings before evaluating the fixed adjustment."""

import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.local_d14 import bill_ratios, booking3, booking3_eval, food_density, ratio_extension
from experiments.local_d14.roster_contrasts import CACHE, REPORT, FEES, odds

SEED = 20270120
CONFIGS = [(age, sigma) for age in (False, True) for sigma in (0.4, 0.6, 1.0)]
PANELS = ("aligned", "third", "block", "repeat", "macro")


def inputs(x, g):
    _, bill, service, _, earth = bill_ratios.inputs(x, g)
    i = np.flatnonzero(earth & (bill < 8000))
    near, far = np.mgrid[-1:2, -1:2].reshape(2, -1)
    mult = np.exp(0.0221 * near + 0.11495 * far)
    levels = np.rint(4 * bill[i, None] / mult).astype(int)
    anchor = np.array([805, 775, 789.58, 792.5])
    gap = np.min(abs(bill[i, None, None] - mult[None, None, :] * anchor[None, :, None]), axis=1)
    deck = np.unique(x.Deck.fillna("?").to_numpy()[i], return_inverse=True)[1]
    cells = 2 * deck + (x.Destination.fillna("?").to_numpy()[i] == "TRAPPIST-1e")
    age = x.Age.to_numpy()[i] >= 24
    shop = x[FEES[1:3]].sum(axis=1).to_numpy()[i]
    weight = service[i] * np.maximum(0, 1 - shop / 100)
    orders, code = np.unique(g, return_inverse=True)
    fold = (np.random.default_rng(SEED).permutation(len(orders)) % 4)[code]
    return i, mult, levels, gap, cells, age, weight, fold


def reconstruct(data, by_age, sigma, bank=None):
    i, mult, levels, gap, cells, age, weight, fold = data
    groups = 2 * cells + age if by_age else cells
    feature = np.zeros(len(fold))
    scores = []
    # Fixed support independent of the held-out prices, including the Gaussian tail.
    bins = int(np.ceil(4 * 8000 / mult.min())) + 17
    for h in range(4):
        train = fold[i] != h
        if bank is not None:
            train &= bank[i]
        query = fold[i] == h
        winners = gap.argmin(1)
        hits = train & (gap.min(1) < 1.3)
        freq = np.bincount(winners[hits], minlength=9) + 1.0
        joint = np.bincount(9 * groups[hits] + winners[hits], minlength=(groups.max() + 1) * 9).reshape(-1, 9)
        probs = joint + 25 * freq / freq.sum()
        prior = (probs / probs.sum(1, keepdims=True))[groups]
        w = prior
        # The same 12 assignments are used for training and query prices.
        # Only reference assignments enter the next histogram.
        index = levels[train].ravel()
        for _ in range(12):
            hist = np.bincount(index, weights=w[train].ravel(), minlength=bins)
            density = gaussian_filter1d(hist, sigma * 4) + 0.003
            joint = prior * density[levels] / mult
            mass = joint.sum(1)
            w = joint / mass[:, None]
        scores.append(float(np.log(4 * mass[query] / density.sum()).sum()))
        change = np.log((0.01 + w[:, 6:].sum(1)) / (0.01 + prior[:, 6:].sum(1)))
        feature[i[query]] = weight[query] * change[query]
    return feature, scores


def choose(data):
    trials = [reconstruct(data, *cfg) for cfg in CONFIGS]
    best = int(np.argmax([sum(row[1]) for row in trials]))
    return (
        trials[best][0],
        CONFIGS[best],
        [
            dict(age=a, sigma=s, log_density=sum(r), by_fold=r)
            for (a, s), (_, r) in zip(CONFIGS, trials, strict=True)
        ],
    )


def previous(x, g):
    data = bill_ratios.inputs(x, g)
    build, labels, _ = food_density.design(x, g)
    return np.stack(
        [
            bill_ratios.design(data)[1],
            ratio_extension.food(x, data),
            (ratio_extension.outer_peak(data, 0.5) + ratio_extension.outer_peak(data, 1)) / 2,
            build(np.ones(len(g)))[labels.index("amount_100")],
        ]
    )


def estimate(z, prev, t, labels, teacher):
    a = prev[:, t]
    beta = (a @ (labels - teacher)) / (16 + a**2 @ (teacher * (1 - teacher)))
    p = expit(odds(teacher) + beta @ a)
    return float(z[t] @ (labels - p) / (32 + z[t] ** 2 @ (p * (1 - p))))


def inner(g, n, ids, key):
    """Verify training and query membership before using cached training-only teacher scores."""
    if key in ("aligned", "third", "full"):
        orders, code = np.unique(g[:n], return_inverse=True)
        fold = (
            (np.random.default_rng(20261214).permutation(len(orders)) % 4)[code]
            if key == "aligned"
            else booking3.partition(g, n)
        )
        with np.load(CACHE / "inner_trees.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids)
            for h, k in enumerate(dict(aligned=range(4), third=range(15, 18), full=[14])[key]):
                t, q = (
                    (np.arange(n), np.arange(n, len(g)))
                    if key == "full"
                    else (np.flatnonzero(fold != h), np.flatnonzero(fold == h))
                )
                np.testing.assert_array_equal(z[f"t{k}"], t)
                np.testing.assert_array_equal(z[f"q{k}"], q)
                yield t, q, z[f"train{k}"]
    else:
        opts = dict(blocked=key == "block", repeat=key == "repeat", macro=key == "macro")
        fold = booking3.partition(g, n, **opts)
        with np.load(booking3.output_dir(**opts) / "comparison.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[:n])
            np.testing.assert_array_equal(z["fold"], fold)
            for k in np.unique(fold):
                t, q = booking3.split(g, n, k, **opts)
                yield t, q, z[f"inner{k}"]


def run():
    x, y, g, ids = booking3.load_manifest()
    n = len(y)
    data = inputs(x, g)
    z, cfg, trials = choose(data)
    print(cfg, [round(r["log_density"], 2) for r in trials], flush=True)
    prev = previous(x, g)
    results = dict(
        protocol="5ed8938",
        price_fold_seed=SEED,
        config=cfg,
        trials=trials,
        limits="Over 300 variants screened before the booking-held reconstruction. The training-bank control retains the same choice of price model. All panels reuse outcomes.",
        eligible_train=int(np.count_nonzero(z[:n])),
        eligible_test=int(np.count_nonzero(z[n:])),
    )
    with np.load(CACHE / "food_density.npz") as f:
        np.testing.assert_array_equal(f["ids"], ids)
        for key in (*PANELS, "full"):
            base = f["aligned" if key == "full" else key]
            fold = np.full(len(g), -1)
            predictions = np.full((2, len(g)), np.nan)
            slopes = []
            for h, (t, q, teacher) in enumerate(inner(g, n, ids, key)):
                assert not np.intersect1d(g[t], g[q]).size and np.all(fold[q] < 0)
                assert t.shape == teacher.shape and np.all((teacher > 0) & (teacher < 1))
                fold[q] = h
                bank = np.zeros(len(g), bool)
                bank[t] = True
                restricted = reconstruct(data, *cfg, bank)[0]
                for j, field in enumerate([z, restricted]):
                    b = estimate(field, prev, t, y[t], teacher)
                    predictions[j, q] = expit(odds(base[q]) + b * field[q])
                    if j == 0:
                        slopes.append(b)
            if key == "full":
                assert np.isfinite(predictions[:, n:]).all()
                results[key] = dict(
                    slope=slopes[0],
                    changes=((predictions[:, n:] >= 0.5) != (base[n:] >= 0.5)).sum(1).tolist(),
                )
            else:
                assert np.isfinite(predictions[:, :n]).all()
                row = dict(slopes=slopes)
                for name, v in zip(("roster", "training_bank"), predictions, strict=True):
                    row[name] = booking3_eval.summary(y, g, fold[:n], base[:n], v[:n])
                results[key] = row
                print(
                    key,
                    row["roster"]["net"],
                    row["roster"]["log_gain"],
                    row["training_bank"]["net"],
                    flush=True,
                )
    print(results["full"])
    (REPORT / "latent_price.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
