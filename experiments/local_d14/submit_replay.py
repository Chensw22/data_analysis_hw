"""Reproduce food_density with one label-masked fit per query, including the official test set."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.local_d14 import (
    adjacent_party,
    adjacent_solo,
    aligned_eval,
    bill_ratios,
    block_validation,
    booking3,
    booking3_eval,
    child_gap,
    earth_residuals,
    europa_position,
    food_density,
    mars_destination,
    mars_ratio,
    mars_tariff,
    missing_share,
    payer_gap,
    ratio_extension,
    repeat_booking,
    sleep_receipts,
    trappist,
)
from experiments.local_d14.roster_contrasts import CACHE, REPORT, odds, profiles, sha256, signals

SEED = 20270119
CHECKPOINTS = ("global_pair", "blend", "ranked", "payer_age", "trappist", "payer_gap", "food_density")


def predict(x, g, ids, t, labels, q, raw):
    """Only labels aligned with t and raw base probabilities aligned with q enter a fit."""
    assert labels.shape == t.shape and np.isin(labels, [0, 1]).all()
    assert not np.intersect1d(g[t], g[q]).size and "Transported" not in x
    size = len(ids)
    y = np.full(size, np.nan)
    y[t] = labels
    base = np.full((3, size), np.nan)
    base[:, q] = raw
    cell = profiles(x, g)[0]
    inner = []
    stages, _ = booking3_eval.stages(x, y, g, ids, None, *base, inner=inner, split_rows=(t, q))
    result = {k: stages[k][q] for k in CHECKPOINTS[:4]}
    deltas, _ = block_validation.shifts(x, y, g, ids, cell, inner)
    extra, _ = repeat_booking.extra(x, y, g, ids, cell, inner)
    p = block_validation.replay(result["payer_age"], {k: v[q] for k, v in (deltas | extra).items()})[
        "nearby_services"
    ]
    teacher = inner[0][2]
    d, w = labels - teacher, teacher * (1 - teacher)
    blocks = [("full", t, q, d, w)]

    def take(parts):
        return parts[0]["full"][..., q]

    def shift(z, source=blocks):
        return take(signals(z, source, size, 16))

    tariff, _ = mars_tariff.fit(mars_tariff.inputs(x, g), g, blocks, size)
    p = expit(odds(p) + take(tariff))
    eligible, target, demo, pos, bills = europa_position.design(x, g)
    eta = europa_position.estimate(np.c_[demo, pos, bills / 5000], eligible, y, g, blocks)
    p = np.where(target[q], expit(take(eta)), p)
    parts = missing_share.likelihood(missing_share.inputs(x, g), g)
    p = expit(odds(p) + take(missing_share.fit(parts, blocks, size)[0]))
    masks, _, pool, paid = earth_residuals.populations(x, g, cell)
    recal = earth_residuals.recalibrate(x, g, ids, cell, y, blocks)
    pair = shift(masks[0], recal)
    solo = take(earth_residuals.alone(x, pool, masks[1], blocks, size))
    spend = take(earth_residuals.spending(x, paid, masks[2], blocks, size)).sum(0)
    p = expit(odds(p) + pair + solo + spend)
    earth, mars, _ = trappist.design(x, g)
    p = result["trappist"] = expit(odds(p) + take(trappist.fit(earth, mars, blocks, size)))
    refreshed = child_gap.refresh(x, y, g, ids, cell, blocks)
    p = expit(odds(p) + shift(child_gap.fields(x, g, cell)[0], refreshed))

    data = bill_ratios.inputs(x, g)
    # The second Mars estimator replaces the first. The Earth term stays unchanged.
    ratios = take(bill_ratios.fit(mars_ratio.fields(data, peak=ratio_extension.PEAK), blocks, size, 8))
    p = expit(odds(p) + ratios + shift(bill_ratios.design(data)[1]) + shift(ratio_extension.food(x, data)))
    outer = (ratio_extension.outer_peak(data, 0.5) + ratio_extension.outer_peak(data, 1)) / 2
    for z in (
        outer,
        sleep_receipts.fields(x, g)[0],
        adjacent_solo.field(x, g)[0],
        adjacent_party.field(x, g),
    ):
        p = expit(odds(p) + shift(z))
    routes = x.Destination.fillna("?").to_numpy()
    p = expit(odds(p) + take(mars_destination.fit(data, routes, y, blocks)[0]))
    delta, _ = payer_gap.estimate(payer_gap.features(x, g)[0], t, q, d, w)
    p = result["payer_gap"] = expit(odds(p) + delta)
    build, names, _ = food_density.design(x, g)
    z = build(np.ones(size))[names.index("amount_100")]
    result["food_density"] = expit(odds(p) + shift(z))
    assert all(v.shape == q.shape and np.all((v > 0) & (v < 1)) for v in result.values())
    return result


def crossfit(x, y, g, ids, fold, bases):
    pred = {k: np.full(len(y), np.nan) for k in CHECKPOINTS}
    for k in np.unique(fold):
        t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        rows = predict(x, g, ids, t, y[t], q, [p[q] for p in bases])
        for name, v in rows.items():
            pred[name][q] = v
        print("predicted", k, len(q), flush=True)
    assert all(np.isfinite(v).all() for v in pred.values())
    return pred


def check(x, y, g, ids, cell):
    n = len(y)
    fold, _, pairs, regional, ranked = aligned_eval.predictions(x, ids, y, g, cell)
    bases = [pairs["pair"], regional, ranked]
    validation = crossfit(x, y, g, ids, fold, bases)
    q = np.arange(n, len(ids))
    test = predict(x, g, ids, np.arange(n), y, q, [p[q] for p in bases])
    errors = {}
    for k in CHECKPOINTS[3:]:
        with np.load(CACHE / (k + ".npz")) as z:
            np.testing.assert_array_equal(z["ids"], ids)
            expected = z["aligned"]
        actual = np.r_[validation[k], test[k]]
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)
        np.testing.assert_array_equal(actual >= 0.5, expected >= 0.5)
        errors[k] = float(np.max(np.abs(actual - expected)))
    path = CACHE / "food_density.csv"
    frame = pd.read_csv(path)
    np.testing.assert_array_equal(frame.PassengerId, ids[q])
    np.testing.assert_array_equal(frame.Transported, test["food_density"] >= 0.5)
    return dict(
        max_abs_error=errors, classification_changes=0, test_rows=len(q), test_csv_sha256=sha256(path)
    )


def run(check_only):
    x, y, g, ids = booking3.load_manifest()
    cell = profiles(x, g)[0]
    audit = check(x, y, g, ids, cell)
    print("four folds and official test", audit, flush=True)
    if check_only:
        return
    fold = booking3.partition(g, len(y), seed=SEED)
    pair, regional, ranked, peak = booking3_eval.predictions(x, y, g, ids, cell, seed=SEED)
    pred = crossfit(x, y, g, ids, fold, [pair, regional, ranked])
    details = {}
    previous = CHECKPOINTS[0]
    for k in CHECKPOINTS:
        row = booking3_eval.summary(y, g, fold, pred[previous], pred[k])
        row.update(
            compared_to=previous,
            fold_correct=np.bincount(fold, weights=(pred[k] >= 0.5) == y).astype(int).tolist(),
        )
        details[k] = row
        previous = k
        print(k, row["correct"], row["accuracy"], row["by_fold"])
    result = dict(
        protocol="2ee4a90",
        seed=SEED,
        orders=len(np.unique(g[: len(y)])),
        sizes=np.bincount(fold).tolist(),
        rows=len(y),
        peak_worker_mib=peak,
        audit=audit,
        stages=details,
        total_over_blend=booking3_eval.summary(y, g, fold, pred["blend"], pred["food_density"]),
        limits="Held-out labels excluded during fitting. Feature choice was informed by prior partitions of these same labels. The full unlabeled roster is visible at prediction time. Intervals resample bookings at fixed predictions.",
    )
    np.savez_compressed(
        booking3.output_dir(False, False, seed=SEED) / "replay.npz", ids=ids[: len(y)], fold=fold, **pred
    )
    (REPORT / "submit_replay.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    with threadpool_limits(1):
        run(parser.parse_args().check_only)
