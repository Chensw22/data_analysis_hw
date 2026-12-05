"""Estimate class spacing using the nearest eligible passenger in each donor booking."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_conformity_ranks_d04.crossfit import mean_odds
from experiments.booking_conformity_ranks_d04.run import (
    OUT as PRIOR,
    rank_features,
    readout,
    representatives,
    spacing,
)
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "all_donor_members_d05"
REPORT = ROOT / "reports" / OUT.name


def nearest(dist, idx, groups, exclude=None):
    chosen = np.empty((len(idx), 8), int)
    radius = np.empty(len(idx))
    for i, row in enumerate(idx):
        seen = set() if exclude is None else {exclude[i]}
        count = 0
        for col, member in enumerate(row):
            book = groups[member]
            if book in seen:
                continue
            seen.add(book)
            chosen[i, count] = member
            count += 1
            if count == 8:
                radius[i] = dist[i, col]
                break
        assert count == 8
    return radius, chosen


def all_spacing(z, donors, y, ask, groups):
    real, duplicates = [], []
    for label in (0, 1):
        rows = donors[y[donors] == label]
        g = groups[rows]
        cloud = z[rows]
        tree = cKDTree(cloud)
        width = int(9 * np.unique(g, return_counts=True)[1].max())
        assert width <= len(g)
        dd, di = tree.query(cloud, k=width)
        qd, qi = tree.query(z[ask], k=width)
        own, _ = nearest(dd, di, g, g)
        dist, nb = nearest(qd, qi, g)
        real.append(np.log((dist + 1e-6) / (np.median(own[nb], axis=1) + 1e-6)))
        duplicates.append(np.log((qd[:, 7] + 1e-6) / (np.median(dd[:, 8][qi[:, :8]], axis=1) + 1e-6)))
    return np.column_stack(real), np.column_stack(duplicates)


def forecast(tag, ids, y, states):
    file = ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz"
    groups = np.asarray([s[:4] for s in ids])
    with np.load(file) as g, np.load(PRIOR / f"{tag}.npz") as a, np.load(PRIOR / f"{tag}_reversed.npz") as b:
        t, q, anchor = g["train"], g["q"], g["anchor"]
        z = np.full((len(ids), g["coords"].shape[1]), np.nan)
        z[np.r_[t, q]] = g["coords"]
        rng = np.random.default_rng(441)
        rep = representatives(anchor, groups, rng)
        held = t[~np.isin(groups[t], groups[anchor])]
        cal, fit = np.array_split(rng.permutation(representatives(held, groups, rng)), 2)
        donors = t[np.isin(groups[t], groups[anchor])]
        assert not set(groups[t]).intersection(groups[q])
        assert not set(groups[donors]).intersection(groups[np.r_[cal, fit]])
        ask = np.r_[cal, fit, q]
        old, offset = spacing(z, rep, y, ask)
        unique, dup = all_spacing(z, donors, y, ask, groups)
        # The same RNG state starts each of the historical label permutations.
        roles_rng = rng.bit_generator.state
        c = np.arange(len(cal))
        f = np.arange(len(cal), len(cal) + len(fit))
        end = np.arange(len(cal) + len(fit), len(ask))
        directions = []
        for ci, fi, baseline in ((c, f, a), (f, c, b)):
            for key, v in (
                ("ids", ids[q]),
                ("donors", ids[rep]),
                ("calibration", ids[ask[ci]]),
                ("readout", ids[ask[fi]]),
            ):
                np.testing.assert_array_equal(baseline[key], v)
            assert baseline["geometry"].item() == sha256(file)
            targets = y[ask[ci]]
            shuffled = targets.copy()
            rng.bit_generator.state = roles_rng
            for name in np.unique(states[ask[ci]]):
                mask = states[ask[ci]] == name
                shuffled[mask] = rng.permutation(targets[mask])
            tail = np.r_[fi, end]
            arms = []
            for distances in (old, unique, dup):
                pair = []
                for labels in (targets, shuffled):
                    x = rank_features(
                        distances[ci], distances[tail], labels, states[ask[ci]], states[ask[tail]]
                    )
                    pair.append(readout(x, offset[tail], y[ask[fi]], len(fi)))
                arms.append(pair)
            for arr, key in zip(arms[0], ("real", "control")):
                np.testing.assert_allclose(arr, baseline[key], rtol=1e-7, atol=1e-8)
            directions.append(arms)
    p = mean_odds(*np.asarray(directions))
    np.savez_compressed(
        OUT / f"{tag}.npz",
        q=q,
        ids=ids[q],
        p=p,
        donors=ids[donors],
        representatives=ids[rep],
        geometry=sha256(file),
    )
    return q, p


def main():
    ids, y, best, known, later = load_booking_conformity()
    f = pd.concat(
        [
            pd.read_csv(ROOT / f"data/raw/{s}.csv", usecols=["PassengerId", "HomePlanet", "CryoSleep"])
            for s in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(ids, f.PassengerId)
    states = (f.HomePlanet.fillna("?") + "/" + f.CryoSleep.map({True: "S", False: "A"}).fillna("?")).to_numpy(
        str
    )
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    n = len(y)
    oof = np.full((4, n), np.nan)
    report = dict(
        reference=59376537,
        folds={},
        method="Use every eligible training passenger from the original donor bookings. For each class use the nearest member per booking and the eighth distinct other booking for the donor radius. Keep the scored calibration splits, control-label permutations, readouts and baseline vote. Replace the scored real-minus-permuted quarter log-odds term with the expanded term. Control allows one booking to fill several nearest-neighbor positions using precisely the same passengers.",
        gate="Require positive five-fold improvement against the official parent, positive native improvement against single representatives, strictly better transferred accuracy than duplicate-booking neighbors, and a nonnegative later fold or three improved folds.",
    )
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        q, p = forecast(tag, ids, y, states)
        change = expit(logit(p[:, 0].clip(1e-7, 1 - 1e-7)) - logit(p[:, 1].clip(1e-7, 1 - 1e-7)))
        updated = replay(best[q], change[0], change[1], 0.25, 1e-7)
        control = replay(best[q], change[0], change[2], 0.25, 1e-7)
        if k == "full":
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            report["changed_test"] = int(((updated >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(
                ids[q],
                best[q],
                change[0],
                change[1],
                updated,
                report,
                version="rank_first_all_donor_bookings",
                weight=0.25,
            )
            return
        oof[:, q] = [updated, control, p[0, 0], p[1, 0]]
        report["folds"][k] = comparison(y[q], best[q], updated)
        if k == 3:
            np.testing.assert_array_equal(np.isfinite(oof[0]), known)
            report["all"] = comparison(y[known], best[:n][known], oof[0, known])
            report["native"] = comparison(y[known], oof[2, known], oof[3, known])
            report["duplicates"] = comparison(y[known], oof[1, known], oof[0, known])
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            gains = [report[s]["net"] for s in ("all", "native", "duplicates")]
            ok = min(gains) > 0 and (
                report["later"]["net"] >= 0 or sum(f["net"] > 0 for f in report["folds"].values()) >= 3
            )
            report["status"] = "eligible" if ok else "retired"
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(report["status"], gains, report["later"]["net"])
            if not ok:
                return


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
