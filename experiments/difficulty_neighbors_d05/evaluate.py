"""Verify swapped support strata and investigate the classifier trained on the new contexts."""

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_class_name_geometry_d04.compare_scored import CONTROL, region_scores
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "difficulty_neighbors_d05"
REPORT = ROOT / "reports" / OUT.name


def read(tag, ids, y, q):
    old = region_scores(CONTROL, tag, 0, ids, y, q)
    with np.load(ART / CONTROL / f"{tag}_geometry.npz") as g, np.load(OUT / f"{tag}_plan.npz") as z:
        t, route, supports = g["train"], g["assignments"][0], g["supports"][0]
        for key, val in (("t", t), ("route", route), ("q", q), ("ids", ids[q])):
            np.testing.assert_array_equal(z[key], val)
        strata, plans = z["strata"], z["plans"]
    heads = np.full((2, len(q)), np.nan)
    keep = []
    for arm, plan in enumerate(plans):
        overlap = []
        for c, s in enumerate(plan):
            assert len(np.unique(s)) == 2048 and np.isin(s, t).all()
            previous = np.bincount(strata[np.searchsorted(t, supports[c])], minlength=4)
            np.testing.assert_array_equal(np.bincount(strata[np.searchsorted(t, s)], minlength=4), previous)
            overlap.append(len(np.intersect1d(s, supports[c])))
            used = route == c
            with np.load(OUT / f"{tag}_{arm}_{c}.npz") as z:
                for key, val in (("training", ids[s]), ("labels", y[s]), ("ids", ids[q[used]])):
                    np.testing.assert_array_equal(z[key], val)
                heads[arm, used] = z["p"]
        keep.append(overlap)
    np.testing.assert_array_equal(keep[0], keep[1])
    assert np.isfinite(heads).all()
    return old, heads, keep[0]


def main():
    ids, y, best, known, later = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f = z["folds"][0, : len(y)]
    old = np.full(len(y), np.nan)
    native = np.full((2, len(y)), np.nan)
    scores = native.copy()
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={}, retained_rows={})
    for k in (4, 0, 1, 2, 3):
        q = np.flatnonzero(known & (f == k))
        a, b, keep = read(f"fold{k}", ids, y, q)
        old[q], native[:, q] = a, b
        scores[:, q] = replay(best[q], a, b, 0.25, 1e-7)
        report["folds"][str(k)] = comparison(y[q], best[q], scores[0, q])
        report["retained_rows"][str(k)] = keep
    np.testing.assert_array_equal(np.isfinite(scores), np.tile(known, (2, 1)))

    def stats(mask):
        return [
            dict(
                native=comparison(y[mask], old[mask], b[mask]),
                transfer=comparison(y[mask], best[: len(y)][mask], p[mask]),
            )
            for b, p in zip(native, scores)
        ]

    report.update(all=stats(known), later=stats(later))
    net, null = [m["transfer"]["net"] for m in report["all"]]
    report["full_fit"] = net > 0 and net >= null and report["folds"]["4"]["net"] >= -1
    if report["full_fit"] and (OUT / "full_1_5.npz").is_file():
        q = np.arange(len(y), len(ids))
        a, b, _ = read("full", ids, y, q)
        final = replay(best[q], a, b[0], 0.25, 1e-7)
        report["test_changes"] = int(((final >= 0.5) != (best[q] >= 0.5)).sum())
        freeze(
            ids[q], best[q], a, b[0], final, report, version="rank_first_difficulty_neighbors", weight=0.25
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(net, null, report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
