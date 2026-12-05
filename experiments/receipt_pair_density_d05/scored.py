"""Independently reconstruct the official receipt interaction from its component predictions."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.receipt_pair_density_d05.interaction import REPORT, forecast
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity, verified_packet


def load():
    version = "proposal_rank_first_receipt_interaction"
    packet, csv = verified_packet(version, "prediction_packet.npz", "59382812", "0.83586")
    ids, y, best, known, later = load_booking_conformity()
    pred = np.full(len(ids), np.nan)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    for k in (*range(5), "full"):
        if k == "full":
            t, q, tag = np.arange(len(y)), np.arange(len(y), len(ids)), "full"
        else:
            t, q, tag = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k)), f"fold{k}"
        a, b, *_ = forecast(tag, ids, y, t, q)
        pred[q] = replay(best[q], a, b[0], 0.25, 1e-7)
        if k == "full":
            with np.load(packet) as z:
                for key, v in (
                    ("ids", ids[q]),
                    ("parent", best[q]),
                    ("old", a),
                    ("new", b[0]),
                    ("weight", 0.25),
                    ("clip", 1e-7),
                ):
                    np.testing.assert_array_equal(z[key], v)
            np.testing.assert_array_equal(csv.PassengerId, ids[q])
            np.testing.assert_array_equal(csv.Transported, pred[q] >= 0.5)
    np.testing.assert_array_equal(np.isfinite(pred[: len(y)]), known)
    return ids, y, pred, known, later


if __name__ == "__main__":
    ids, y, p, known, later = load()
    receipt = next((ROOT / "reports/proposal_rank_first_receipt_interaction/online_attempts").glob("*.json"))
    result = dict(
        reference="59382812",
        public_score="0.83586",
        receipt_sha256=sha256(receipt),
        replayed_test_rows=len(ids) - len(y),
        held_rows=int(known.sum()),
        held_correct=int(((p[: len(y)][known] >= 0.5) == y[known]).sum()),
        later_correct=int(((p[: len(y)][later] >= 0.5) == y[later]).sum()),
    )
    (REPORT / "scored_replay.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)
