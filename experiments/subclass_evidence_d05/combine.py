"""Replay the simultaneous effects of two trained corrections to the same scored parent."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_exception_d05.scored import load as receipt
from experiments.subclass_evidence_d05.readout import REPORT
from experiments.subclass_evidence_d05.scored import load as subclass
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import load_booking_conformity


def main():
    ids, y, base, known, later = load_booking_conformity()
    values = [base]
    for loader in (receipt, subclass):
        found, labels, model, valid, late = loader()
        for a, b in ((found, ids), (labels, y), (valid, known), (late, later)):
            np.testing.assert_array_equal(a, b)
        values.append(model)
    old, a, b = values
    total = replay(a, old, b, 1, 1e-7)
    odds = logit(np.stack(values).clip(1e-7, 1 - 1e-7))
    candidates = dict(
        parent=old,
        receipt=a,
        subclass=b,
        joint=total,
        mean=expit(odds.mean(0)),
        median=expit(np.median(odds, axis=0)),
    )
    report = dict(
        protocol=sha256(REPORT / "joint_replay_protocol.json"),
        references=["59376537", "59379002", "59382556"],
    )
    for label, mask in (("overall", known), ("later", later)):
        idx = np.flatnonzero(mask)
        report[label] = {name: comparison(y[idx], old[idx], v[idx]) for name, v in candidates.items()}
        da, db = (v[idx] >= 0.5 for v in (a, b))
        report[label]["both_changed"] = int(((da != (old[idx] >= 0.5)) & (db != (old[idx] >= 0.5))).sum())
        report[label]["log_odds_increment_correlation"] = float(
            np.corrcoef(odds[1, idx] - odds[0, idx], odds[2, idx] - odds[0, idx])[0, 1]
        )

    def gain(stage, model):
        return report[stage][model]["net"]

    report["export"] = gain("overall", "joint") > max(
        gain("overall", k) for k in ("parent", "receipt", "subclass")
    ) and gain("later", "joint") >= max(gain("later", k) for k in ("parent", "receipt", "subclass"))
    if report["export"]:
        q = np.arange(len(y), len(ids))
        report["test_changes_relative_to_receipt"] = int(((total[q] >= 0.5) != (a[q] >= 0.5)).sum())
        freeze(
            ids[q],
            a[q],
            old[q],
            b[q],
            total[q],
            report,
            version="rank_first_joint_receipt_difficulty",
            weight=1.0,
        )
    (REPORT / "joint_replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        {k: v["net"] for k, v in report["overall"].items() if isinstance(v, dict)},
        report["export"],
        flush=True,
    )


if __name__ == "__main__":
    main()
