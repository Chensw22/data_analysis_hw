"""Align the 83.235% full-fit predictions and the matching held-booking replay."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from kaggle_workflow import sha256
from prepare_causilo_first_release import combine

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
RUN = "proposal_rank_first_causilo_incumbent"


def load():
    with np.load(ART / "dec02_audit_exact_profile_donors/aligned.npz") as history:
        ids, y, old, known, later = (history[k] for k in ("ids", "y", "parent", "known", "later"))
    with np.load(ART / "causilo_full_d02/aligned.npz") as scores:
        np.testing.assert_array_equal(ids, scores["ids"])
        local = combine(scores["causilo_full"][:len(y)], old[:len(y)], 2)
    report = ROOT / "reports" / RUN
    receipt_file, = (report / "online_attempts").glob("*.json")
    receipt = json.loads(receipt_file.read_text())
    assert receipt["submission_ref"] == "59254610" and receipt["evaluation"]["Public Score"] == "0.83235"
    out = ART / RUN
    assert sha256(out / "submission.csv") == receipt["file_sha256"]
    with np.load(out / "prediction_packet.npz") as packet:
        np.testing.assert_array_equal(packet["ids"], ids[len(y):])
        np.testing.assert_array_equal(packet["parent"], old[len(y):])
        deployed = combine(packet["raw"], packet["parent"], packet["weight"])
    submitted = pd.read_csv(out / "submission.csv")
    np.testing.assert_array_equal(submitted.PassengerId, ids[len(y):])
    np.testing.assert_array_equal(submitted.Transported, deployed >= .5)
    return ids, y, np.r_[local, deployed], known, later


if __name__ == "__main__":
    ids, y, probability, known, later = load()
    correct = (probability[:len(y)] >= .5) == y
    print({"known_correct": int(correct[known].sum()), "known": int(known.sum()),
           "later_correct": int(correct[later].sum()), "later": int(later.sum()),
           "verified_test_rows": len(ids)-len(y)})
