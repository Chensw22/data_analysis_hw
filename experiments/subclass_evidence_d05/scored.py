"""Replay the two scored difficulty-odds models from held and full-training calibration data."""

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.subclass_evidence_d05.readout import REPORT, forecast
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity, verified_packet

EXPORTS = {
    "pooled": ("rank_first_pooled_difficulty_odds", "59382556", "0.83586"),
    "first": ("rank_first_conditional_difficulty_odds", "59382350", "0.83563"),
}


def load(mode="pooled"):
    version, ref, score = EXPORTS[mode]
    packet, csv = verified_packet("proposal_" + version, "prediction_packet.npz", ref, score)
    ids, y, best, known, later = load_booking_conformity()
    result = np.full(len(ids), np.nan)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f = z["folds"][0, : len(y)]
    for k in (*range(5), "full"):
        q = np.arange(len(y), len(ids)) if k == "full" else np.flatnonzero(known & (f == k))
        a, b, _ = forecast("full" if k == "full" else f"fold{k}", ids, y, q, mode)
        result[q] = replay(best[q], a[0], b[0], 0.5, 1e-7)
        if k == "full":
            with np.load(packet) as z:
                for key, val in (
                    ("ids", ids[q]),
                    ("parent", best[q]),
                    ("old", a[0]),
                    ("new", b[0]),
                    ("weight", 0.5),
                    ("clip", 1e-7),
                ):
                    np.testing.assert_array_equal(z[key], val)
            np.testing.assert_array_equal(csv.PassengerId, ids[q])
            np.testing.assert_array_equal(csv.Transported, result[q] >= 0.5)
    np.testing.assert_array_equal(np.isfinite(result[: len(y)]), known)
    return ids, y, result, known, later


if __name__ == "__main__":
    report = {}
    for mode, (name, ref, score) in EXPORTS.items():
        ids, y, p, known, later = load(mode)
        root = ROOT / "reports" / ("proposal_" + name)
        receipt = next((root / "online_attempts").glob("*.json"))
        report[mode] = dict(
            reference=ref,
            public_score=score,
            receipt_sha256=sha256(receipt),
            replayed_test_rows=len(ids) - len(y),
            held_rows=int(known.sum()),
            held_correct=int(((p[: len(y)][known] >= 0.5) == y[known]).sum()),
            later_correct=int(((p[: len(y)][later] >= 0.5) == y[later]).sum()),
        )
    (REPORT / "scored_replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)
