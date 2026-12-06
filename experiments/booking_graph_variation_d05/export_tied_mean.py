"""Export the original four-way probability mean from the four verified scored models."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_graph_variation_d05.anchor_sensitivity import (
    comparison,
    difficulty,
    exception,
    receipt,
)
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import load_booking_conformity

VERSION = "rank_first_tied_probability_mean"
STUDY = ROOT / "reports/booking_graph_variation_d05/tied_barycenter.json"
MEMBERS = ("59376537", "59379002", "59382556", "59382812")


def load_members():
    ids, y, first, known, later = load_booking_conformity()
    members = [first]
    for load_member in (exception, difficulty, receipt):
        roster, labels, probabilities, held, last = load_member()
        for actual, expected in ((roster, ids), (labels, y), (held, known), (last, later)):
            np.testing.assert_array_equal(actual, expected)
        members.append(probabilities)
    return ids, y, np.stack(members), known, later


def main():
    study = json.loads(STUDY.read_text())
    assert tuple(study["parents"]) == MEMBERS
    reference = study["pools"]["linear"]["base"]
    ids, y, members, known, later = load_members()
    scores = members.mean(axis=0)
    for label, mask in (("overall", known), ("later", later)):
        q = np.flatnonzero(mask)
        assert comparison(y[q], members[0, q], scores[q]) == reference[label]
    ids = ids[len(y):]
    members = members[:, len(y):]
    scores = scores[len(y):]
    assert members.shape == (len(MEMBERS), 4277) and np.isfinite(members).all()
    name = "proposal_" + VERSION
    out, report = (ROOT / base / name for base in ("artifacts", "reports"))
    for folder in (out, report):
        folder.mkdir(exist_ok=True)
    packet = out / "prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet, ids=ids, refs=MEMBERS, members=members)
    with np.load(packet) as archive:
        np.testing.assert_array_equal(archive["refs"], MEMBERS)
        np.testing.assert_array_equal(archive["ids"], ids)
        np.testing.assert_array_equal(archive["members"], members)
        restored = archive["members"].mean(axis=0)
    np.testing.assert_array_equal(scores, restored)
    csv = out / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids, Transported=scores >= .5)).to_csv(csv, index=False)
    pd.DataFrame(dict(PassengerId=ids, probability=scores, reload_probability=restored)).to_csv(
        out / "test_probabilities.csv", index=False
    )
    manifest = validate_submission(csv, ROOT / "data/official/test.csv")
    assert manifest["sha256"] == reference["csv_sha256"]
    manifest.update(version=VERSION, training_rows=len(y), model_sha256=sha256(packet),
                    reload_difference=0, changed=int(((members[0] >= .5) != (scores >= .5)).sum()))
    selection = dict(
        version=VERSION, members=MEMBERS, pooling="Equal arithmetic mean of all four probabilities.",
        study_sha256=sha256(STUDY), historical_gate_passed=study["eligible_pool"],
        rationale="Exploratory evaluation of the primary pool fixed before the historical review. "
                  "The mean corrected three errors of the earliest tied model and introduced none on the "
                  "held rows. The strongest individual member corrected two more rows than the mean.",
        overall=reference["overall"], later=reference["later"],
    )
    for folder in (out, report):
        for file, item in (("manifest.json", manifest), ("selection.json", selection)):
            (folder / file).write_text(json.dumps(item, indent=2) + "\n")
    print(manifest)


if __name__ == "__main__":
    main()
