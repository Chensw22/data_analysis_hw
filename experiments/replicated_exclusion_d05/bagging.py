"""Prospective repeat of the unfiltered half-booking estimate on three new booking assignments."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.replicated_exclusion_d05.run import (
    ART,
    comparison,
    contrast,
    freeze,
    load_booking_conformity,
    replay,
    replicas,
    states,
)

SEEDS = (27121, 39097, 58123)
OUT = ART / "bagged_exclusion_d05"
REPORT = ROOT / "reports" / OUT.name


def main():
    ids, y, best, known, later = load_booking_conformity()
    state = states(ids)
    n = len(y)
    report = dict(
        reference=59376537,
        folds={},
        seeds=SEEDS,
        method="Average the unfiltered opposite-spacing log-odds increment from six half-sized models fitted on three new complementary booking assignments. Exclude the exploratory partition 6083 entirely. Each half has separate donor, calibration and readout bookings. Measure each new assignment and its exact expected label-displacement control. Shares the same outer passengers and anchor representation as earlier work.",
        gate="Export for exploration if the pooled candidate beats the scored parent and its pooled displaced control, the late fold is nonnegative and at least two of the three new assignments improve versus the incumbent.",
    )
    oof = np.full((5, n), np.nan)
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        arms = []
        for seed in SEEDS:
            row, p = replicas(tag, ids, y, state, seed, out=OUT)
            if arms:
                np.testing.assert_array_equal(row, arms[0][0])
            arms.append((row, contrast(p, 1).mean(0), contrast(p, 2).mean(0)))
        q = arms[0][0]
        real = np.stack([a[1] for a in arms])
        null = np.mean([a[2] for a in arms], axis=0)
        mid = np.full(len(q), 0.5)

        def move(delta):
            return replay(best[q], mid, expit(delta), 0.25, 1e-7)

        pooled = real.mean(0)
        pred = move(pooled)
        if k == "full":
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            report["changed_test"] = int(((pred >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(
                ids[q],
                best[q],
                mid,
                expit(pooled),
                pred,
                report,
                version="rank_first_bagged_booking_exclusion",
                weight=0.25,
            )
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            return
        oof[:, q] = [pred, move(null), *[move(v) for v in real]]
        report["folds"][k] = comparison(y[q], best[q], pred)
        if k == 3:
            np.testing.assert_array_equal(known, np.isfinite(oof[0]))
            report["all"] = comparison(y[known], best[:n][known], oof[0, known])
            report["control"] = comparison(y[known], oof[1, known], oof[0, known])
            report["repeats"] = [comparison(y[known], best[:n][known], v[known]) for v in oof[2:]]
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            ok = (
                min(report[v]["net"] for v in ("all", "control")) > 0
                and report["later"]["net"] >= 0
                and sum(r["net"] > 0 for r in report["repeats"]) >= 2
            )
            report["status"] = "eligible" if ok else "retired"
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(
                report["status"],
                [report[v]["net"] for v in ("all", "control", "later")],
                [r["net"] for r in report["repeats"]],
                flush=True,
            )
            if not ok:
                return


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
