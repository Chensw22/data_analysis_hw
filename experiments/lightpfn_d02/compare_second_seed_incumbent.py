"""Compare the two-seed predictions with scored incumbent submission 59254610."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from kaggle_workflow import sha256
from prepare_causilo_first_release import combine
from scored_causilo_incumbent import load


def run():
    ids, y, incumbent, known, later = load()
    n = len(y)
    directory = ROOT/"artifacts/causilo_seed17771_d02"
    report = ROOT/"reports/causilo_seed17771_d02"
    output = {"scored_incumbent_ref": "59254610", "public_accuracy": .83235, "models": {}}
    first = json.loads((report/"fullfit.json").read_text())
    with np.load(ROOT/"artifacts/dec02_audit_exact_profile_donors/aligned.npz") as old:
        np.testing.assert_array_equal(ids, old["ids"])
        previous = old["parent"]
    cv = directory/"aligned.npz"
    with np.load(cv) as archive:
        np.testing.assert_array_equal(ids, archive["ids"])
        for column in ("seed17771", "mean_441_17771"):
            test_file = directory/f"{column}_fullfit_probabilities.csv"
            assert sha256(test_file) == first["outputs"][column]["probability_sha256"]
            test = pd.read_csv(test_file)
            np.testing.assert_array_equal(test.PassengerId, ids[n:])
            probabilities = np.r_[archive[column][:n], test.probability]
            for name, score in (("raw", probabilities), ("incumbent_weight_2", combine(probabilities, previous, 2))):
                b = score >= .5
                is_correct = b[:n] == y
                was_correct = (incumbent[:n] >= .5) == y
                values = {}
                for population, mask in (("known", known), ("early", known&~later), ("later", later)):
                    values[population] = {"rows": int(mask.sum()), "accuracy": float(is_correct[mask].mean()),
                                          "incumbent_accuracy": float(was_correct[mask].mean()),
                                          "repairs": int(np.sum(mask & is_correct & ~was_correct)),
                                          "damage": int(np.sum(mask & ~is_correct & was_correct))}
                original = incumbent[n:] >= .5
                values["test"] = {"rows":len(original), "changes":int(np.sum(b[n:] != original)),
                                  "false_to_true":int(np.sum(b[n:] & ~original)), "true_to_false":int(np.sum(original & ~b[n:]))}
                output["models"][f"{column}_{name}"] = values
    output["fold_prediction_sha256"] = sha256(cv)
    (report/"against_59254610.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output),flush=True)


if __name__ == "__main__":
    run()
