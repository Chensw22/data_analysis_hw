"""Recompute the upload bytes directly from the fully fitted native probability tables."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from experiments.booking_surname_origin_d05.graph import OUT, REPORT
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import ART, load_booking_conformity


def review():
    ids, y, parent, _, _ = load_booking_conformity()
    q = np.arange(len(y), len(ids))
    means = []
    for family in ("tree", "context"):
        with np.load(OUT / f"full_refit_{family}.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[q])
            np.testing.assert_array_equal(z["labels"], y[z["s"]])
            native = z["p"]
            means.append(logit(native[1, 1].clip(1e-7, 1 - 1e-7)) - logit(native[0, 0].clip(1e-7, 1 - 1e-7)))
    tree, context = means
    common = np.where(
        np.sign(tree) == np.sign(context), np.sign(tree) * np.minimum(abs(tree), abs(context)), 0
    )
    predicted = expit(logit(parent[q].clip(1e-7, 1 - 1e-7)) + 0.25 * common)
    base = ART / "proposal_rank_first_native_origin_refit"
    output = base / "submission.csv"
    check = validate_submission(output, ROOT / "data/official/test.csv")
    replay = pd.DataFrame(dict(PassengerId=ids[q], Transported=predicted >= 0.5)).to_csv(index=False).encode()
    assert replay == output.read_bytes() and check["rows"] == len(q) == 4277
    saved = pd.read_csv(base / "test_probabilities.csv")
    np.testing.assert_allclose(saved["probability"], predicted, rtol=0, atol=1e-7)
    receipts = [json.loads(path.read_text()) for path in (ROOT / "reports").glob("*/online_attempts/*.json")]
    result = dict(
        reference=59376537,
        **check,
        changed=int(((predicted >= 0.5) != (parent[q] >= 0.5)).sum()),
        native_sources={f: sha256(OUT / f"full_refit_{f}.npz") for f in ("tree", "context")},
        checked_receipts=len(receipts),
        identical_receipts=[
            r.get("submission_ref") for r in receipts if r.get("file_sha256") == check["sha256"]
        ],
        maximum_probability_difference=float(abs(saved["probability"].to_numpy() - predicted).max()),
    )
    (REPORT / "export_review.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    review()
