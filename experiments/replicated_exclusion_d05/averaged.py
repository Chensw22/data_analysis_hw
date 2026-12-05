"""Combine two ways of reading the lower spacing tail at fixed total evidence weight."""

from pathlib import Path
import json
import sys

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.replicated_exclusion_d05 import two_tails, pooled
from experiments.replicated_exclusion_d05.run import (
    ART,
    comparison,
    freeze,
    load_booking_conformity,
    replay,
    states,
)

REPORT = ROOT / "reports/averaged_spacing_tails_d05"
VERSION = "rank_first_averaged_spacing_tails"


def main():
    ids, y, best, known, later = load_booking_conformity()
    state = states(ids)
    n = len(y)
    studies = ((two_tails.estimate, two_tails.OUT), (pooled.estimate, ART / "pooled_opponent_spacing_d05"))
    report = dict(
        reference=59376537,
        folds={},
        method="Average the changes from two estimates of lower-tail rank information: the within-class rank curvature and the unconditional rank of distance to the opposite donor class. Keep their total transferred coefficient at one quarter. Average the full-sized and complementary half-sized booking designs equally inside each method. Each method has its own matched-control model. This is an exploratory combination informed by the two source studies on the same development passengers.",
        gate="Both components individually improve on the main-account replay and beat their own controls there. Their mean must improve on both the incumbent and mean control and preserve accuracy on the late fold, with no outer fold losing passengers. Submit only a distinct export.",
    )
    oof = np.full((6, n), np.nan)
    for k in (4, 0, 1, 2, 3, "full"):
        records = []
        for measure, directory in studies:
            q, p = two_tails.forecast(
                "full" if k == "full" else f"fold{k}", ids, y, state, measure, directory
            )
            if records:
                np.testing.assert_array_equal(records[0][0], q)
            logits = np.average(logit(np.clip(p, 1e-7, 1 - 1e-7)), axis=0, weights=[0.5, 0.25, 0.25])
            records.append((q, logits[1] - logits[0], logits[2] - logits[0]))
        mid = np.full(len(q), 0.5)

        def move(v):
            return replay(best[q], mid, expit(v), 0.25, 1e-7)

        real = np.mean([v[1] for v in records], axis=0)
        null = np.mean([v[2] for v in records], axis=0)
        pred = move(real)
        if k == "full":
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            report["changed_test"] = int(((pred >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(ids[q], best[q], mid, expit(real), pred, report, version=VERSION, weight=0.25)
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            return
        oof[:, q] = [
            pred,
            move(null),
            move(records[0][1]),
            move(records[0][2]),
            move(records[1][1]),
            move(records[1][2]),
        ]
        report["folds"][k] = comparison(y[q], best[q], pred)
        if k == 3:
            np.testing.assert_array_equal(known, np.isfinite(oof[0]))

            def cmp(a, b):
                return comparison(y[known], a[known], b[known])

            report["all"] = cmp(best[:n], oof[0])
            report["control"] = cmp(oof[1], oof[0])
            for idx, key in ((2, "curvature"), (4, "opposing")):
                report[key] = cmp(best[:n], oof[idx])
                report[key + "_control"] = cmp(oof[idx + 1], oof[idx])
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            gains = [
                report[v]["net"]
                for v in ("all", "control", "curvature", "curvature_control", "opposing", "opposing_control")
            ]
            ok = (
                min(gains) > 0
                and min(v["net"] for v in report["folds"].values()) >= 0
                and report["later"]["net"] >= 0
            )
            report["status"] = "eligible" if ok else "retired"
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(report["status"], gains, flush=True)
            if not ok:
                return


if __name__ == "__main__":
    REPORT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
