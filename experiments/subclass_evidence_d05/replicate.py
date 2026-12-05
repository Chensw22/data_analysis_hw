"""Measure sensitivity to the independent bookings used to learn the subclass readout."""

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_exception_d05.evaluate import average
from experiments.subclass_evidence_d05.readout import OUT, REPORT, forecast
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

MODES = ("first", "second", "pooled", "averaged")
ARMS = ("true", "random_labels", "shuffled_features")


def variants(tag, ids, y, q, *, compatible=False):
    values = {m: forecast(tag, ids, y, q, m, compatible=compatible) for m in MODES[:3]}
    values["averaged"] = (*[average(values["first"][i], values["second"][i]) for i in (0, 1)], [])
    return values


def main(compatible=False):
    protocol = "compatible_protocol.json" if compatible else "replication_protocol.json"
    output = "compatible.json" if compatible else "replication.json"
    version = "rank_first_compatible_difficulty_cells" if compatible else "rank_first_pooled_difficulty_odds"
    ids, y, best, known, later = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f = z["folds"][0, : len(y)]
    old, new, score = (np.full((4, 3, len(y)), np.nan) for _ in range(3))
    report = dict(
        reference=59376537,
        protocol=sha256(REPORT / protocol),
        folds={},
        coefficients={},
        probes={},
    )
    for k in (4, 0, 1, 2, 3):
        tag = f"fold{k}"
        q = np.flatnonzero(known & (f == k))
        report["folds"][tag], report["coefficients"][tag] = {}, {}
        with np.load(OUT / f"{tag}_second.npz") as z:
            report["probes"][tag] = z["probe_max"].tolist()
        for i, (m, (a, b, notes)) in enumerate(variants(tag, ids, y, q, compatible=compatible).items()):
            old[i][:, q], new[i][:, q] = a, b
            score[i][:, q] = replay(best[q], a, b, 0.5, 1e-7)
            report["folds"][tag][m] = comparison(y[q], best[q], score[i, 0, q])
            if notes:
                report["coefficients"][tag][m] = [row["expanded_coef"][-2:] for row in notes]
    assert np.array_equal(np.isfinite(score), np.broadcast_to(known, score.shape))
    report["evaluation"] = {}
    for i, m in enumerate(MODES):
        report["evaluation"][m] = {
            name: dict(
                native=comparison(y[known], old[i, j, known], new[i, j, known]),
                overall=comparison(y[known], best[: len(y)][known], score[i, j, known]),
                later=comparison(y[later], best[: len(y)][later], score[i, j, later]),
            )
            for j, name in enumerate(ARMS)
        }
    if not compatible:
        primary = json.loads((REPORT / "results.json").read_text())
        for name in ARMS:
            assert primary["arms"][name]["transfer"] == report["evaluation"]["first"][name]["overall"]
    report["pooled_vs_first"] = comparison(y[known], score[0, 0, known], score[2, 0, known])
    pooled = report["evaluation"]["pooled"]
    n = pooled["true"]["overall"]["net"]
    report["full_fit"] = (
        report["evaluation"]["second"]["true"]["overall"]["net"] > 0
        and n > 0
        and n >= max(pooled[arm]["overall"]["net"] for arm in ARMS[1:])
        and pooled["true"]["later"]["net"] >= 0
    )
    if compatible:
        report["full_fit"] &= report["evaluation"]["first"]["true"]["overall"]["net"] > 0 and n > max(
            pooled[arm]["overall"]["net"] for arm in ARMS[1:]
        )
    if report["full_fit"] and (OUT / "full_second.npz").exists():
        q = np.arange(len(y), len(ids))
        a, b, _ = forecast("full", ids, y, q, "pooled", compatible=compatible)
        result = replay(best[q], a[0], b[0], 0.5, 1e-7)
        report["test_changes"] = int(((result >= 0.5) != (best[q] >= 0.5)).sum())
        freeze(
            ids[q],
            best[q],
            a[0],
            b[0],
            result,
            report,
            version=version,
            weight=0.5,
        )
    (REPORT / output).write_text(json.dumps(report, indent=2) + "\n")
    print(
        {m: report["evaluation"][m]["true"]["overall"]["net"] for m in MODES}, report["full_fit"], flush=True
    )


if __name__ == "__main__":
    main("--compatible" in sys.argv)
