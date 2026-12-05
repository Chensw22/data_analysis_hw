"""Fit outcome-specific tangent planes using distinct donor bookings, then calibrate held distances."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_conformity_ranks_d04.crossfit import mean_odds
from experiments.booking_conformity_ranks_d04.run import OUT as PRIOR, rank_features, readout, spacing
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "local_receipt_geometry_d05"
REPORT = ROOT / "reports" / OUT.name


def normal_fraction(delta, plane):
    tangent = np.einsum("ij,ijk->ik", delta, plane)
    length = np.sum(delta**2, axis=1)
    return np.clip(1 - np.sum(tangent**2, axis=1) / np.maximum(length, 1e-16), 0, 1)


def geometry(z, donors, y, ask):
    real, control = [], []
    for label in (0, 1):
        cloud = z[donors[y[donors] == label]]
        tree = cKDTree(cloud)
        radii, near = tree.query(cloud, k=25)
        points = cloud[near]
        centers = points.mean(axis=1)
        _, _, vectors = np.linalg.svd(points - centers[:, None], full_matrices=False)
        planes = vectors[:, :4].transpose(0, 2, 1)
        rng = np.random.default_rng(441)
        displaced = np.empty(len(cloud), int)
        for cell in np.array_split(np.argsort(radii[:, -1], kind="stable"), 10):
            order = rng.permutation(cell)
            displaced[order] = np.roll(order, 1)
        assert (displaced != np.arange(len(cloud))).all()
        nearest = tree.query(z[ask], k=1)[1]
        delta = z[ask] - centers[nearest]
        real.append(normal_fraction(delta, planes[nearest]))
        control.append(normal_fraction(delta, planes[displaced[nearest]]))
    return np.column_stack(real), np.column_stack(control)


def forecast(
    tag,
    ids,
    y,
    states,
    *,
    measure=geometry,
    out=OUT,
    calibrators=(rank_features, rank_features),
    donor_offset=None,
):
    file = ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz"
    pos = pd.Index(ids)
    groups = np.array([s[:4] for s in ids])
    with (
        np.load(file) as source,
        np.load(PRIOR / f"{tag}.npz") as a,
        np.load(PRIOR / f"{tag}_reversed.npz") as b,
    ):
        q, t = source["q"], source["train"]
        coords = np.full((len(ids), source["coords"].shape[1]), np.nan)
        coords[np.r_[t, q]] = source["coords"]
        for packet in (a, b):
            np.testing.assert_array_equal(packet["ids"], ids[q])
            assert packet["geometry"].item() == sha256(file)
        for first, second in (("donors", "donors"), ("calibration", "readout"), ("readout", "calibration")):
            np.testing.assert_array_equal(a[first], b[second])
        donor, cal, fit = (pos.get_indexer(a[key]) for key in ("donors", "calibration", "readout"))
        assert min(np.r_[donor, cal, fit]) >= 0
        unique = np.r_[donor, cal, fit]
        assert len(set(groups[unique])) == len(unique) and np.isin(unique, t).all()
        assert not set(groups[t]).intersection(groups[q])
        ask = np.r_[cal, fit, q]
        radial, offset = spacing(coords, donor, y, ask)
        model_offset = offset if donor_offset is None else donor_offset(tag, ids, y, donor, ask)
        measured, null = (radial, radial) if measure is None else measure(coords, donor, y, ask)
        predictions = []
        role1 = np.arange(len(cal))
        role2 = np.arange(len(cal), len(cal) + len(fit))
        query = np.arange(len(cal) + len(fit), len(ask))
        for held, training, packet in ((role1, role2, a), (role2, role1, b)):
            test = np.r_[training, query]

            def features(v, transform=rank_features):
                return transform(v[held], v[test], y[ask[held]], states[ask[held]], states[ask[test]])

            base = features(radial)
            arrays = [
                base,
                np.c_[base, features(measured, calibrators[0])[:, 1:]],
                np.c_[base, features(null, calibrators[1])[:, 1:]],
            ]
            results = [readout(v, model_offset[test], y[ask[training]], len(training)) for v in arrays]
            original = (
                results[0]
                if donor_offset is None
                else readout(base, offset[test], y[ask[training]], len(training))
            )
            np.testing.assert_allclose(original, packet["real"], atol=4e-7, rtol=1e-6)
            predictions.append(results)
        base, real, displaced = mean_odds(*np.asarray(predictions))
    np.savez_compressed(
        out / f"{tag}.npz",
        ids=ids[q],
        q=q,
        donors=ids[donor],
        source=sha256(file),
        native=real,
        old=base,
        displaced=displaced,
    )
    return q, base, real, displaced


def main(
    *,
    measure=geometry,
    out=OUT,
    method=None,
    version="rank_first_local_booking_planes",
    control="displaced planes",
    calibrators=(rank_features, rank_features),
    donor_offset=None,
):
    ids, y, best, known, later = load_booking_conformity()
    df = pd.concat(
        [
            pd.read_csv(ROOT / f"data/raw/{s}.csv", usecols=["PassengerId", "HomePlanet", "CryoSleep"])
            for s in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(df.PassengerId, ids)
    states = (
        df.HomePlanet.fillna("?") + "/" + df.CryoSleep.map({True: "S", False: "A"}).fillna("?")
    ).to_numpy(str)
    out.mkdir(exist_ok=True)
    report_dir = ROOT / "reports" / out.name
    report_dir.mkdir(exist_ok=True)
    n = len(y)
    oof = np.full((4, n), np.nan)
    report = dict(
        reference=59376537,
        folds={},
        method=method
        or "In each outcome class fit local four-dimensional principal planes at the 25 nearest distinct donor bookings. For every held passenger measure the fraction of squared displacement perpendicular to the closest donor's plane. Fit two extra class-conditional rank features on top of the exact scored radial readout in each direction and average both directions on the log odds scale. Control replaces the plane with another donor's plane from the same class and local-radius decile, preserving centers and displacement vectors.",
        gate=f"Export only if five-fold native accuracy, transfer versus incumbent, and transfer versus {control} all improve, and the late fold is nonnegative or three folds improve.",
    )
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        q, old, real, displaced = forecast(
            tag, ids, y, states, measure=measure, out=out, calibrators=calibrators, donor_offset=donor_offset
        )
        updated = replay(best[q], old, real, 0.25, 1e-7)
        comparison_score = replay(best[q], old, displaced, 0.25, 1e-7)
        if k == "full":
            assert np.array_equal(q, np.arange(n, len(ids)))
            report["test_changes"] = int(((updated >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(
                ids[q],
                best[q],
                old,
                real,
                updated,
                report,
                version=version,
                weight=0.25,
            )
            return
        oof[:, q] = [updated, comparison_score, old, real]
        report["folds"][k] = comparison(y[q], best[q], updated)
        if k == 3:
            np.testing.assert_array_equal(np.isfinite(oof[0]), known)
            report["all"] = comparison(y[known], best[:n][known], oof[0, known])
            report["native"] = comparison(y[known], oof[2, known], oof[3, known])
            report["displaced"] = comparison(y[known], oof[1, known], oof[0, known])
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            gains = [report[s]["net"] for s in ("all", "native", "displaced")]
            eligible = min(gains) > 0 and (
                report["later"]["net"] >= 0 or sum(f["net"] > 0 for f in report["folds"].values()) >= 3
            )
            report["status"] = "eligible" if eligible else "retired"
            (report_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(report["status"], gains, report["later"]["net"])
            if not eligible:
                return


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
