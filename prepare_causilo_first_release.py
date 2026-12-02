"""Freeze the standalone full fit and an incumbent blend before either public evaluation."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from kaggle_workflow import sha256, validate_submission

ROOT = Path(__file__).resolve().parent
PARENT = "proposal_d01_replicated_missing_receipts"


def combine(p, parent, incumbent_weight):
    return expit(logit(p) + np.where(parent, 1, -1) * np.log(incumbent_weight))


def freeze(version, incumbent_weight):
    source = ROOT / "artifacts/causilo_fullfit_d02"
    target = ROOT / "artifacts" / f"proposal_{version}"
    report = ROOT / "reports" / f"proposal_{version}"
    source_report = ROOT / "reports/causilo_fullfit_d02/manifest.json"
    provenance = json.loads(source_report.read_text())
    assert provenance["train_rows"] == 8693 and provenance["members"] == 4
    for item in ("full_fit_submission.csv", "full_fit_probabilities.csv"):
        assert sha256(source / item) == provenance["files_sha256"][str((source / item).relative_to(ROOT))]
    target.mkdir(exist_ok=True)
    report.mkdir(exist_ok=True)
    ids_and_probs = pd.read_csv(source / "full_fit_probabilities.csv", float_precision="round_trip")
    ids = ids_and_probs.PassengerId.to_numpy(str)
    raw = ids_and_probs.probability.to_numpy()
    parent = pd.read_csv(ROOT / "artifacts" / PARENT / "submission.csv")
    np.testing.assert_array_equal(ids, parent.PassengerId)
    p = combine(raw, parent.Transported, incumbent_weight)
    csv = target / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids, Transported=p >= .5)).to_csv(csv, index=False)
    if incumbent_weight == 1:
        assert sha256(csv) == sha256(source / "full_fit_submission.csv")
    checked = validate_submission(csv, ROOT / "data/official/test.csv")
    packet = target / "prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet, ids=ids, raw=raw, parent=parent.Transported.to_numpy(), weight=incumbent_weight)
    with np.load(packet) as saved:
        np.testing.assert_array_equal(saved["ids"], ids)
        reloaded = combine(saved["raw"], saved["parent"], saved["weight"])
        np.testing.assert_array_equal(reloaded, p)
    prediction = pd.read_csv(csv)
    np.testing.assert_array_equal(ids, prediction.PassengerId)
    np.testing.assert_array_equal(reloaded >= .5, prediction.Transported)
    pd.DataFrame(dict(PassengerId=ids, probability=p, reload_probability=reloaded)).to_csv(
        target / "test_probabilities.csv", index=False)
    with np.load(ROOT / "artifacts/dec02_audit_exact_profile_donors/aligned.npz") as history:
        old, y = history["parent"], history["y"]
        with np.load(ROOT / "artifacts/causilo_full_d02/aligned.npz") as scores:
            np.testing.assert_array_equal(scores["ids"], history["ids"])
            np.testing.assert_array_equal(ids, history["ids"][len(y):])
            np.testing.assert_array_equal(old[len(y):], parent.Transported)
            edits = (combine(scores["causilo_full"], old, incumbent_weight) >= .5) != old
        wrong = old[:len(y)] != y
        performance = {name: {"rows": int(history[name].sum()),
                              "fixed": int((edits[:len(y)] & history[name] & wrong).sum()),
                              "harmed": int((edits[:len(y)] & history[name] & ~wrong).sum())}
                       for name in ("known", "early", "later")}
    manifest = dict(**checked, version=version, training_rows=8693,
                    changed=int((prediction.Transported != parent.Transported).sum()),
                    model_sha256=sha256(packet), reload_difference=0, full_fit_manifest_sha256=sha256(source_report))
    selection = dict(version=version, incumbent_odds_weight=incumbent_weight, validation=performance,
                     reference=59199611, threshold_selection="Weights 1 and 2 were fixed before either public score. The second is exploratory after inspecting historical validation at odds of 2 and 4.")
    for folder in (target, report):
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (folder / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    freeze("rank_first_causilo_default", 1)
    freeze("rank_first_causilo_incumbent", 2)
