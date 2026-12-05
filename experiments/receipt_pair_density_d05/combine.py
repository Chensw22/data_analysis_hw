"""Test the new scored interaction in combination with both previously replayed corrections."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_exception_d05.scored import load as exception
from experiments.receipt_pair_density_d05.scored import REPORT, load as density
from experiments.subclass_evidence_d05.scored import load as difficulty
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import load_booking_conformity


def main():
    ids, y, base, known, later = load_booking_conformity()
    scores = {"parent": base}
    for name, loader in (("exception", exception), ("difficulty", difficulty), ("density", density)):
        pids, labels, score, held, late = loader()
        for a, b in ((pids, ids), (labels, y), (held, known), (late, later)):
            np.testing.assert_array_equal(a, b)
        scores[name] = score
    two = replay(scores["exception"], base, scores["difficulty"], 1.0, 1e-7)
    all_three = replay(two, base, scores["density"], 1.0, 1e-7)
    scores.update(previous_joint=two, all_three=all_three)
    report = dict(
        protocol=sha256(REPORT / "combined_protocol.json"),
        references=["59376537", "59379002", "59382556", "59382812"],
    )
    for phase, mask in (("overall", known), ("later", later)):
        idx = np.flatnonzero(mask)
        report[phase] = {k: comparison(y[idx], base[idx], s[idx]) for k, s in scores.items()}
        changes = np.stack(
            [
                (scores[name][idx] >= 0.5) != (base[idx] >= 0.5)
                for name in ("exception", "difficulty", "density")
            ]
        )
        report[f"{phase}_change_counts"] = np.bincount(changes.sum(0), minlength=4).tolist()
    prev = json.loads((ROOT / "reports/subclass_evidence_d05/joint_replay.json").read_text())
    for phase in ("overall", "later"):
        assert report[phase]["previous_joint"] == prev[phase]["joint"]
    baseline = [k for k in scores if k != "all_three"]
    report["export"] = report["overall"]["all_three"]["net"] > max(
        report["overall"][k]["net"] for k in baseline
    ) and report["later"]["all_three"]["net"] >= max(report["later"][k]["net"] for k in baseline)
    if report["export"]:
        q = np.arange(len(y), len(ids))
        report["test_changes_relative_to_best"] = int(((all_three[q] >= 0.5) != (base[q] >= 0.5)).sum())
        freeze(
            ids[q],
            two[q],
            base[q],
            scores["density"][q],
            all_three[q],
            report,
            version="rank_first_combined_receipt_interactions",
            weight=1.0,
        )
    (REPORT / "combined.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v["net"] for k, v in report["overall"].items()}, report["export"], flush=True)


if __name__ == "__main__":
    main()
