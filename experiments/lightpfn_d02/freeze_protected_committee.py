"""Export the cross-fitted committee with the historical two-to-one vote."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit

from foundation_committee import ART, ROOT, load_cluster, sha256, source_probabilities, weights
from kaggle_workflow import validate_submission


VERSION = "rank_first_protected_committee"
NAME = f"proposal_{VERSION}"


def replay(logits, coefficients, previous):
    return expit(logits @ coefficients + np.where(previous, np.log(2.), -np.log(2.)))


def run():
    ids, y, anchor, known, later = load_cluster()
    n = len(y)
    names, matrix, old = source_probabilities(ids, y, known)
    earlier = known & ~later
    coef = weights(matrix[:n][earlier], y[earlier])
    summary = ROOT / "reports/rank_first/foundation_committee.json"
    evidence = json.loads(summary.read_text())
    assert evidence["sources"] == names
    np.testing.assert_allclose(coef, [evidence["weights"]["4"][name] for name in names], rtol=0, atol=1.e-10)
    test = ids[n:]
    probability = replay(matrix[n:], coef, old[n:])
    with np.load(ART / "foundation_committee_d02.npz") as checked:
        np.testing.assert_array_equal(checked["ids"], ids)
        np.testing.assert_allclose(expit(checked["protected"][n:]), probability, rtol=0, atol=1.e-12)
        np.testing.assert_array_equal(checked["protected"][n:] >= 0, probability >= .5)
    folder, report = ART / NAME, ROOT / "reports" / NAME
    for path in (folder, report):
        path.mkdir(exist_ok=True)
    packet = folder / "prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet, ids=test, names=names, coefficients=coef, logits=matrix[n:], previous=old[n:])
    with np.load(packet) as saved:
        np.testing.assert_array_equal(saved["ids"], test)
        np.testing.assert_array_equal(saved["names"], names)
        np.testing.assert_array_equal(saved["logits"], matrix[n:])
        np.testing.assert_array_equal(saved["previous"], old[n:])
        restored = replay(saved["logits"], saved["coefficients"], saved["previous"])
    np.testing.assert_array_equal(restored, probability)
    csv = folder / "submission.csv"
    pd.DataFrame(dict(PassengerId=test, Transported=probability >= .5)).to_csv(csv, index=False)
    probs = folder / "test_probabilities.csv"
    pd.DataFrame(dict(PassengerId=test, probability=probability, reload_probability=restored)).to_csv(probs, index=False)
    decoded = pd.read_csv(probs, float_precision="round_trip")
    np.testing.assert_array_equal(decoded.PassengerId, test)
    np.testing.assert_array_equal(decoded.probability, probability)
    np.testing.assert_array_equal(decoded.reload_probability, restored)
    checks = validate_submission(csv, ROOT / "data/official/test.csv")
    changes = int(((anchor[n:] >= .5) != (probability >= .5)).sum())
    assert changes == evidence["results"]["protected"]["test_changes"]
    manifest = dict(**checks, version=VERSION, training_rows=n, changed=changes,
                    model_sha256=sha256(packet), reload_difference=0)
    selection = dict(version=VERSION, reference=59258194, sources=names, training_rows_for_weights=int(earlier.sum()),
                     weights=dict(zip(names, coef.tolist())), validation=evidence["results"]["protected"],
                     rule="Fit convex log-odds weights on earlier out-of-booking scores. "
                          "Add the fixed signed historical log(2) vote to the full-fit committee.",
                     limitations=evidence["design"], study_sha256=sha256(summary))
    for dest in (folder, report):
        for name, data in (("manifest.json", manifest), ("selection.json", selection)):
            (dest / name).write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    run()
