"""Compare genuine class-balanced regional subclasses with identical-sized shuffled subclasses."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_class_name_geometry_d04.compare_scored import CONTROL, region_scores
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "regional_difficulty_d05"
REPORT = ROOT / "reports" / OUT.name


def forecast(tag, ids, y, q):
    with np.load(ART / CONTROL / f"{tag}_geometry.npz") as z:
        np.testing.assert_array_equal(z["q"], q)
        supports, route = z["supports"][0], z["assignments"][0]
    old = region_scores(CONTROL, tag, 0, ids, y, q)
    head = np.full((2, len(q)), np.nan)
    for c, s in enumerate(supports):
        use = route == c
        with np.load(OUT / f"{tag}_region{c}.npz") as z:
            for key, v in (("s", s), ("train", ids[s]), ("q", q[use]), ("ids", ids[q[use]])):
                np.testing.assert_array_equal(z[key], v)
            np.testing.assert_array_equal(z["labels"] // 2, np.tile(y[s], (2, 1)))
            head[:, use] = z["joint"][:, :, 2:].sum(2)
    with np.load(ART / "risk_subclasses_d05" / f"{tag}_balanced.npz") as z:
        np.testing.assert_array_equal(z["q"], q)
        ordinary = z["joint"][:, :, 2:].sum(2)
    with np.load(ART / "tabicl_four_view_d03" / f"{tag}_ordinary.npz") as z:
        np.testing.assert_array_equal(z["query"], q)
        binary = z["p"]
    assert np.isfinite(head).all()

    def rel(a, b):
        return expit(logit(a.clip(1e-7, 1 - 1e-7)) - logit(b.clip(1e-7, 1 - 1e-7)))

    return ((old, head), (rel(old, binary), rel(head, ordinary)))


def main():
    ids, y, best, known, later = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        folds = z["folds"][0, : len(y)]
    direct = np.full(len(y), np.nan)
    native = np.full((2, len(y)), np.nan)
    scores = np.full((2, 2, len(y)), np.nan)
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={})
    for k in (4, 0, 1, 2, 3):
        q = np.flatnonzero(known & (folds == k))
        options = forecast(f"fold{k}", ids, y, q)
        direct[q], native[:, q] = options[0]
        for i, (a, b) in enumerate(options):
            scores[i, :, q] = replay(best[q], a, b, 0.25, 1e-7).T
        report["folds"][str(k)] = [comparison(y[q], best[q], scores[i, 0, q]) for i in range(2)]
    np.testing.assert_array_equal(np.isfinite(scores), np.tile(known, (2, 2, 1)))
    report["native"] = [comparison(y[known], direct[known], p[known]) for p in native]
    for name, mask in (("all", known), ("later", later)):
        report[name] = [[comparison(y[mask], best[: len(y)][mask], p[mask]) for p in rows] for rows in scores]
    good = [
        i
        for i, (real, placebo) in enumerate(report["all"])
        if real["net"] > 0 and real["net"] >= placebo["net"] and report["later"][i][0]["net"] >= -1
    ]
    report["selection"] = good[0] if good else None
    if (
        good
        and (OUT / "full_region5.npz").is_file()
        and (ART / "risk_subclasses_d05/full_balanced.npz").is_file()
    ):
        q = np.arange(len(y), len(ids))
        a, b = forecast("full", ids, y, q)[good[0]]
        final = replay(best[q], a, b[0], 0.25, 1e-7)
        report["test_changes"] = int(((final >= 0.5) != (best[q] >= 0.5)).sum())
        freeze(ids[q], best[q], a, b[0], final, report, version="rank_first_regional_difficulty", weight=0.25)
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print([[p["net"] for p in row] for row in report["all"]], report["selection"], flush=True)


if __name__ == "__main__":
    main()
