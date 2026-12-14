"""Replay the frozen local model with contiguous ranges of booking IDs held out together."""

import argparse
import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.local_d14.booking3 import (
    BLOCK_DIR,
    BLOCK_SEED,
    WIDTH,
    WEIGHT,
    partition,
    load_manifest,
    profiles,
)
from experiments.local_d14.booking3_eval import predictions, stages, summary
from experiments.local_d14.cabin_recovery import references
from experiments.local_d14.evaluate import compare
from experiments.local_d14.roster_contrasts import (
    CACHE,
    REPORT,
    odds,
    budgets,
    last_names,
    receipt_features,
    sha256,
)
from experiments.local_d14.payer_pair import direction, pairs
from experiments.local_d14.second_fares import levels, distance
from experiments.local_d14.neighborhoods import charges, solo_fields, choose
from experiments.local_d14.mars_neighborhood import features as mars_features
from experiments.zone_d14.assess import paired

FINAL = CACHE / "mars_neighborhood.npz"
NAMES = ("rare", "registration", "payer_pair", "second_fares", "solo", "charges", "mars_neighborhood")


def fields(x, g, ids, cell, ref=None):
    high, one = receipt_features(x, g, cell, ref=ref)
    total, count, home, paid = budgets(x, g, cell)
    gap = distance(total + 0.5 * count, levels())
    price = paid & (((home == 0) & (gap <= 1)) | ((home == 1) & (gap > 30) & ~high))
    deck = x.Deck.fillna("?").to_numpy()
    active = (cell == 2) & np.isfinite(total) & (deck != "?")
    design = np.array(
        [
            high,
            one,
            last_names(ids, g, cell)[0],
            direction(total, *pairs(g, cell < 2, total)),
            price,
            charges(x, g, cell, ref=ref)[0],
            mars_features(total, deck, g, active, ref).mean(0),
        ],
        float,
    )
    zone = solo_fields(x, cell, ref)[0]
    return design, zone


def shifts(x, y, g, ids, cell, inner, training_index=False):
    n = len(y)
    if not training_index:
        design, zone = fields(x, g, ids, cell)
    delta = np.full((len(NAMES), n), np.nan)
    radii = []
    for t, q, p in inner:
        assert not np.intersect1d(g[t], g[q]).size and np.isnan(delta[:, q]).all()
        if training_index:
            ref = np.zeros(len(ids), bool)
            ref[t] = True
            design, zone = fields(x, g, ids, cell, ref)
        a = design[:, t]
        grad = y[t] - p
        w = p * (1 - p)
        beta = (a @ grad) / (np.array([8, 8, 16, 16, 8, 16, 16]) + (a * a) @ w)
        hi, one, order, both, price, other, mars = design[:, q] * beta[:, None]
        neighborhood, r = choose(zone[None], t, q, grad, w, 16)
        radii.append(int(r[0]))
        delta[:, q] = np.vstack([np.maximum(hi, one), order, both, price, neighborhood[0], other, mars])
    covered = inner[0][1] if len(inner) == 1 else slice(None)
    assert np.isfinite(delta[:, covered]).all()
    return dict(zip(NAMES, delta, strict=True)), radii


def replay(p, deltas):
    out = {}
    for name, d in deltas.items():
        p = expit(odds(p) + d)
        out[name] = p
    return out


def old_check(x, y, g, ids, cell):
    # Verify the same implementation against an existing fit, including all stored intermediate probabilities.
    fold = partition(g, len(y))
    a, b, c, _ = predictions(x, y, g, ids, cell)
    inner = []
    prior, _ = stages(x, y, g, ids, fold, a, b, c, inner=inner)
    changes, _ = shifts(x, y, g, ids, cell, inner)
    seq = replay(prior["payer_age"], changes)
    err = {}
    for name, v in dict(
        payer_age=prior["payer_age"],
        roster_contrasts=seq["registration"],
        payer_pair=seq["payer_pair"],
        second_fares=seq["second_fares"],
        neighborhoods=seq["charges"],
        mars_neighborhood=seq["mars_neighborhood"],
    ).items():
        if name == "payer_age":
            with np.load(CACHE / "booking3/comparison.npz") as z:
                expected = z[name]
        else:
            with np.load(CACHE / f"{name}.npz") as z:
                np.testing.assert_array_equal(z["ids"], ids)
                np.testing.assert_array_equal(z["y"], y)
                expected = z["third"][: len(y)]
        np.testing.assert_allclose(v, expected, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(v >= 0.5, expected >= 0.5)
        err[name] = float(np.max(np.abs(v - expected)))
    return err


def block_interval(g, y, base, new):
    idx = (g[: len(y)] - 1) // WIDTH
    return paired(idx, y, base, odds(new) - odds(base))["interval"]


def errors(ids, y, g, cell, final):
    _, hard = references(y, g, ids)
    for name in ("second_fares", "neighborhoods", "mars_neighborhood"):
        with np.load(CACHE / f"{name}.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids)
            np.testing.assert_array_equal(z["y"], y)
            missed = np.all([(z[k][: len(y)] >= 0.5) != y for k in ("chosen", "aligned", "third")], axis=0)
            hard &= missed
    assert hard.sum() == 808
    wrong = (final >= 0.5) != y
    return dict(
        previous_common=int(hard.sum()),
        still_wrong=int((wrong & hard).sum()),
        still_wrong_by_cell=np.bincount(cell[: len(y)][wrong & hard], minlength=6).tolist(),
        missed_in_all_four=int((missed & wrong).sum()),
        gap_to_98=(98 * len(y) + 99) // 100 - int((~wrong).sum()),
    )


def solo_check(x, y, g, fold, base, shift):
    # Alternative specified from earlier development runs, before opening this partition.
    cabin = x.CabinNumber.fillna(0).to_numpy()[: len(y)]
    taper = np.clip(2 - cabin / 750, 0, 1)
    whole = expit(odds(base) + shift)
    reduced = expit(odds(base) + shift * taper)
    by_section = {}
    for j in range(3):
        ix = np.flatnonzero((shift != 0) & (np.minimum(cabin // 500, 2) == j))
        by_section[str(500 * j)] = dict(rows=len(ix), **compare(y, base, shift, ix))
    return dict(
        method="G solo adjustment by cabin number, both sides. Compare to a linear taper from cabin 750 to 1500, chosen after inspecting earlier partitions.",
        by_section=by_section,
        taper_against_original=summary(y, g, fold, whole, reduced),
    )


def run(check_only=False):
    x, y, g, ids = load_manifest()
    n = len(y)
    cell = profiles(x, g)[0]
    err = old_check(x, y, g, ids, cell)
    print("three-fold replay", err, flush=True)
    if check_only:
        return
    fold = partition(g, n, True)
    block = (g[:n] - 1) // WIDTH
    assert not np.intersect1d(g[:n], g[n:]).size
    assert all(len(np.unique(fold[block == j])) == 1 for j in np.unique(block))
    a, b, c, peak = predictions(x, y, g, ids, cell, blocked=True)
    inner = []
    raw, coef = stages(x, y, g, ids, fold, a, b, c, inner=inner)
    d, radii = shifts(x, y, g, ids, cell, inner)
    cold, cold_radii = shifts(x, y, g, ids, cell, inner, True)
    extra = replay(raw["payer_age"], d)
    final = extra["mars_neighborhood"]
    restricted = replay(raw["payer_age"], cold)["mars_neighborhood"]
    report = dict(
        model="bae9b80",
        frozen_sha256=sha256(FINAL),
        method="Shuffle consecutive 64-order blocks with seed 20261227 and take the shuffled index modulo four. Refit every supervised stage with disjoint blocks. Report cumulative predictions per stage and gains against the preceding stage. No tuning on this partition before scoring.",
        limits="The labels were previously used to choose model families and corrections. Main prediction uses unlabeled roster features. The alternate limits receipt and cabin neighbor lookup to outer training orders but retains unlabeled roster normalization and group fields. Intervals resample fixed predictions.",
        seed=BLOCK_SEED,
        width=WIDTH,
        rows=n,
        orders=len(np.unique(g[:n])),
        blocks=len(np.unique(block)),
        folds=np.bincount(fold).tolist(),
        weights_sha256=WEIGHT,
        max_worker_mib=peak,
        old_replay_max_error=err,
        coefficients=coef,
        solo_radii=radii,
        training_index_radii=cold_radii,
        errors=errors(ids, y, g, cell, final),
        solo_check=solo_check(x, y, g, fold, extra["second_fares"], d["solo"]),
        stages={},
    )
    prev = raw["global_pair"]
    for k, v in {**raw, **extra}.items():
        report["stages"][k] = summary(y, g, fold, prev, v)
        prev = v
        print(k, report["stages"][k]["correct"], report["stages"][k]["net"])
    for key, base, new in (
        ("from_blend", raw["blend"], final),
        ("later", raw["payer_age"], final),
        ("limited_index", raw["payer_age"], restricted),
    ):
        row = summary(y, g, fold, base, new)
        row["block_interval"] = block_interval(g, y, base, new)
        report[key] = row
        print(key, row["by_fold"], row["block_interval"])
    report["by_group"] = {}
    for j in np.unique(cell[:n]):
        q = cell[:n] == j
        report["by_group"][str(j)] = dict(
            rows=int(q.sum()),
            early_errors=int(((raw["payer_age"][q] >= 0.5) != y[q]).sum()),
            final_errors=int(((final[q] >= 0.5) != y[q]).sum()),
        )
    np.savez_compressed(
        BLOCK_DIR / "comparison.npz",
        ids=ids[:n],
        group=g[:n],
        y=y,
        fold=fold,
        region=b,
        restricted=restricted,
        **raw,
        **extra,
        **{f"inner{i}": p for i, (_, _, p) in enumerate(inner)},
    )
    (REPORT / "block_validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    with threadpool_limits(1):
        run(cli.parse_args().check)
