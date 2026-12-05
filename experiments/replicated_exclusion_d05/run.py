"""Replicate a class-exclusion correction with independent donor, calibration and readout bookings."""

from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_conformity_ranks_d04.crossfit import mean_odds
from experiments.booking_conformity_ranks_d04.run import spacing, rank_features, readout
from experiments.local_receipt_geometry_d05.run import (
    ART,
    PRIOR,
    comparison,
    forecast,
    freeze,
    load_booking_conformity,
    replay,
    sha256,
)
from experiments.opposite_spacing_ranks_d05.run import exclusion

WEAK = ART / "opposite_spacing_ranks_d05"
OUT = ART / "replicated_exclusion_d05"
REPORT = ROOT / "reports" / OUT.name


def half(coords, donor, cal, fit, q, y, state):
    rows = np.r_[cal, fit, q]
    dist, offset = spacing(coords, donor, y, rows)
    left = np.arange(len(cal))
    right = np.arange(len(cal), len(cal) + len(fit))
    query = np.arange(len(cal) + len(fit), len(rows))
    estimates = []
    for c, f in ((left, right), (right, left)):
        ask = np.r_[f, query]
        args = (dist[c], dist[ask], y[rows[c]], state[rows[c]], state[rows[ask]])
        base = rank_features(*args)
        results = [readout(base, offset[ask], y[rows[f]], len(f))]
        for real in (True, False):
            features = np.c_[base, exclusion(*args, real=real)[:, 1:]]
            results.append(readout(features, offset[ask], y[rows[f]], len(f)))
        estimates.append(results)
    return mean_odds(*np.asarray(estimates))


def replicas(tag, ids, y, state, seed=6083, out=OUT):
    geom = ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz"
    with np.load(geom) as g, np.load(PRIOR / f"{tag}.npz") as p:
        t, q = g["train"], g["q"]
        np.testing.assert_array_equal(p["ids"], ids[q])
        assert p["geometry"].item() == sha256(geom)
        groups = np.array([v[:4] for v in ids])
        assert not np.isin(groups[t], groups[q]).any()
        ix = pd.Index(ids)
        roles = [ix.get_indexer(p[key]) for key in ("donors", "calibration", "readout")]
        flat = np.concatenate(roles)
        assert np.isin(flat, t).all() and len(np.unique(groups[flat])) == len(flat)
        rng = np.random.default_rng(seed)
        plans = [np.array_split(rng.permutation(s), 2) for s in roles]
        path = out / (f"{tag}.npz" if seed == 6083 else f"{tag}_{seed}.npz")
        if not path.exists():
            coords = np.full((len(ids), g["coords"].shape[1]), np.nan)
            coords[np.r_[t, q]] = g["coords"]
            pred = [half(coords, d, c, f, q, y, state) for d, c, f in zip(*plans, strict=True)]
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                q=q,
                ids=ids[q],
                source=sha256(geom),
                pred=pred,
                **{f"role{i}_{j}": ids[s] for i, plan in enumerate(plans) for j, s in enumerate(plan)},
            )
            tmp.replace(path)
    with np.load(path) as z:
        for i, plan in enumerate(plans):
            for j, s in enumerate(plan):
                np.testing.assert_array_equal(z[f"role{i}_{j}"], ids[s])
        np.testing.assert_array_equal(z["q"], q)
        np.testing.assert_array_equal(z["ids"], ids[q])
        assert z["source"].item() == sha256(geom)
        return q, z["pred"]


def predictions(tag, ids, y, state):
    q, halves = replicas(tag, ids, y, state)
    full = WEAK / f"{tag}.npz"
    if not full.exists():
        forecast(
            tag,
            ids,
            y,
            state,
            measure=None,
            out=WEAK,
            calibrators=(partial(exclusion, real=True), partial(exclusion, real=False)),
        )
    with np.load(full) as z:
        np.testing.assert_array_equal(z["ids"], ids[q])
        original = np.stack([z["old"], z["native"], z["displaced"]])
    return q, np.concatenate([original[None], halves])


def contrast(sets, col):
    return logit(np.clip(sets[:, col], 1e-7, 1 - 1e-7)) - logit(np.clip(sets[:, 0], 1e-7, 1 - 1e-7))


def combine(delta):
    full, a, b = delta
    agree = (full * a > 0) & (full * b > 0)
    return np.where(agree, (a + b) / 2, 0.0)


def states(ids):
    frames = [
        pd.read_csv(ROOT / f"data/official/{s}.csv", usecols=["PassengerId", "HomePlanet", "CryoSleep"])
        for s in ("train", "test")
    ]
    raw = pd.concat(frames, ignore_index=True)
    np.testing.assert_array_equal(ids, raw.PassengerId)
    return (
        raw.HomePlanet.fillna("?") + "/" + raw.CryoSleep.map({True: "S", False: "A"}).fillna("?")
    ).to_numpy(str)


def main():
    ids, y, best, known, later = load_booking_conformity()
    state = states(ids)
    report = dict(
        reference=59376537,
        folds={},
        method="Split each of the original donor, calibration and readout booking sets into two random halves. Each replica uses just its own three sets and swaps calibration/readout roles. Transfer the average class-exclusion log-odds change of the two replicas only where both agree in sign with the original fitted direction. All predictors share the pre-existing anchor-trained embedding. Controls use expected class membership under label displacement, or omit the full-model sign check.",
        gate="For an exploratory release require a positive overall change across at least two improving folds, a nonnegative late fold and neither half alone losing correct predictions. The candidate must match or beat both the displaced-class control and the unconfirmed half average.",
    )
    n = len(y)
    oof = np.full((5, n), np.nan)
    for k in (4, 0, 1, 2, 3, "full"):
        full = k == "full"
        q, native = predictions("full" if full else f"fold{k}", ids, y, state)
        d = contrast(native, 1)
        control = contrast(native, 2)
        mid = np.full(len(q), 0.5)

        def move(v):
            return replay(best[q], mid, expit(v), 0.25, 1e-7)

        change = combine(d)
        pred = move(change)
        if full:
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            report["changed_test"] = int(((pred >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(
                ids[q],
                best[q],
                mid,
                expit(change),
                pred,
                report,
                version="rank_first_replicated_exclusion",
                weight=0.25,
            )
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            return
        oof[:, q] = [pred, move(combine(control)), move(d[1]), move(d[2]), move((d[1] + d[2]) / 2)]
        report["folds"][k] = comparison(y[q], best[q], pred)
        if k == 3:
            np.testing.assert_array_equal(known, np.isfinite(oof[0]))
            for i, name in enumerate(("all", "null", "half_a", "half_b", "mean")):
                report[name] = comparison(y[known], best[:n][known], oof[i, known])
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            gain = report["all"]["net"]
            ok = (
                gain > 0
                and gain >= max(report[key]["net"] for key in ("null", "mean"))
                and min(report[key]["net"] for key in ("half_a", "half_b", "later")) >= 0
                and sum(f["net"] > 0 for f in report["folds"].values()) >= 2
            )
            report["status"] = "eligible" if ok else "retired"
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(
                report["status"],
                [report[k]["net"] for k in ("all", "null", "half_a", "half_b", "mean", "later")],
                flush=True,
            )
            if not ok:
                return


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
