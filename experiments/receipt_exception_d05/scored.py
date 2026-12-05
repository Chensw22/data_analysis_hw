"""Replay the tied official submission and all five held booking folds."""

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.receipt_exception_d05.evaluate import OUT, REPORT
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity, verified_packet


def load():
    name = "proposal_rank_first_conditional_exception_encoding"
    packet, csv = verified_packet(name, "prediction_packet.npz", "59379002", "0.83586")
    ids, y, best, known, later = load_booking_conformity()
    scores = np.full(len(ids), np.nan)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        fold = z["folds"][0, : len(y)]
    for k in (0, 1, 2, 3, 4, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        q = np.arange(len(y), len(ids)) if k == "full" else np.flatnonzero(known & (fold == k))
        with np.load(OUT / f"{tag}_conditional.npz") as z:
            np.testing.assert_array_equal(z["q"], q)
            np.testing.assert_array_equal(z["ids"], ids[q])
            scores[q] = replay(best[q], z["direct"], z["conditional"], 0.25, 1e-7)
            if k == "full":
                with np.load(packet) as f:
                    for key, val in (
                        ("ids", ids[q]),
                        ("parent", best[q]),
                        ("old", z["direct"]),
                        ("new", z["conditional"]),
                        ("weight", 0.25),
                        ("clip", 1e-7),
                    ):
                        np.testing.assert_array_equal(f[key], val)
                np.testing.assert_array_equal(csv.PassengerId, ids[q])
                np.testing.assert_array_equal(csv.Transported, scores[q] >= 0.5)
    np.testing.assert_array_equal(np.isfinite(scores[: len(y)]), known)
    return ids, y, scores, known, later


if __name__ == "__main__":
    ids, y, p, known, later = load()
    receipt = next(
        (ROOT / "reports/proposal_rank_first_conditional_exception_encoding/online_attempts").glob("*.json")
    )
    result = dict(
        submission_ref="59379002",
        public_score="0.83586",
        previous_best_ref="59376537",
        official_receipt=sha256(receipt),
        reproduced_test_rows=len(ids) - len(y),
        held_correct=int(((p[: len(y)][known] >= 0.5) == y[known]).sum()),
        held_rows=int(known.sum()),
        later_correct=int(((p[: len(y)][later] >= 0.5) == y[later]).sum()),
    )
    (REPORT / "scored_replay.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
