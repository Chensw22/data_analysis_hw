"""Rebuild the graph update from both classifiers and check sensitivity to stronger held references."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments.native_graph_context_d05.run import OUT, REPORT
from experiments.booking_graph_variation_d05.export_tied_mean import load_members, MEMBERS
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.causilo_full_control_d03.run import comparison
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256, validate_submission


def changes(tag, ids, y):
    src = OUT / f"{tag}.npz"
    t, q = get_rows(tag)
    with np.load(src) as z:
        for key, target in (
            ("ids", ids[q]),
            ("q", q),
            ("t", t),
            ("labels", y[t]),
            ("protocol", sha256(REPORT / "protocol.json")),
        ):
            np.testing.assert_array_equal(z[key], target)
        p = z["p"].astype(np.float64)
    assert p.shape == (3, 2, len(q)) and ((p > 0) & (p < 1)).all()
    p = np.clip(p, 1e-7, 1 - 1e-7)
    # First get the likelihood ratio relative to the quadratic graph for each model.
    # The production readout geometrically pools the two model odds before taking this ratio.
    ratio = (p[1:] * (1 - p[0])) / (p[0] * (1 - p[1:]))
    multiplier = np.exp(np.sum(np.log(ratio), axis=1) / 8)
    return q, multiplier


def apply(parent, multiplier):
    p = np.clip(parent, 1e-7, 1 - 1e-7)
    return p * multiplier / (1 - p + p * multiplier)


def main():
    ids, y, members, known, later = load_members()
    mean = members.mean(0)
    previous = json.loads((REPORT / "results.json").read_text())
    review = dict(protocol=sha256(REPORT / "protocol.json"), history={})
    for prefix in ("fold", "alt"):
        scores = {}
        for i in range(5):
            tag = f"{prefix}{i}"
            q, m = changes(tag, ids, y)
            if prefix == "fold":
                parents = {n: b[q] for n, b in zip(MEMBERS, members, strict=True)} | {
                    "four_tied_mean": mean[q]
                }
            else:
                root = ROOT / "artifacts/independent_booking_partition_d05"
                with np.load(root / f"fold{i}_readouts.npz") as z:
                    np.testing.assert_array_equal(z["ids"], ids[q])
                    prior = z["parent"]
                parents = {"original_reference": prior} | references(tag, ids, y, members[0])
            for name, p in parents.items():
                if name not in scores:
                    scores[name] = np.full((3, len(y)), np.nan)
                scores[name][:, q] = np.vstack((p, apply(p, m)))
        scope = {"all": known if prefix == "fold" else np.ones(len(y), bool), "later": later}
        if prefix == "alt":
            scope["outside_original_8532"] = ~known
        results = {}
        for name, prob in scores.items():
            np.testing.assert_array_equal(np.isfinite(prob), np.broadcast_to(scope["all"], prob.shape))
            results[name] = {
                k: {
                    arm: comparison(y[ix], prob[0, ix], pred[ix])
                    for arm, pred in zip(("real", "shuffled"), prob[1:], strict=True)
                }
                for k, ix in scope.items()
            }
        reference = MEMBERS[0] if prefix == "fold" else "original_reference"
        official = previous["historical" if prefix == "fold" else "repartitioned"]["overall"]["both_native"]
        for arm, legacy in [("real", "real"), ("shuffled", "sham")]:
            r = results[reference]["all"][arm]
            for key in ("correct_after", "fixed", "harmed", "net"):
                assert r[key] == official[legacy]["transfer"][key]
        review["history"][prefix] = results
    name = "proposal_rank_first_native_graph_context"
    signed = ROOT / "reports" / name
    if (signed / "manifest.json").is_file():
        base = ROOT / "artifacts" / name
        q, m = changes("full", ids, y)
        np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
        pred = apply(members[0, q], m[0])
        exported = pd.read_csv(base / "test_probabilities.csv")
        np.testing.assert_array_equal(exported.PassengerId, ids[q])
        np.testing.assert_array_equal(exported.probability >= 0.5, pred >= 0.5)
        np.testing.assert_allclose(exported.probability, pred, atol=2e-6, rtol=0)
        csv = pd.DataFrame(dict(PassengerId=ids[q], Transported=pred >= 0.5)).to_csv(index=False).encode()
        assert csv == (base / "submission.csv").read_bytes()
        manifest = json.loads((signed / "manifest.json").read_text())
        digest = validate_submission(base / "submission.csv", ROOT / "data/official/test.csv")["sha256"]
        assert (
            sha256(base / "prediction_packet.npz") == manifest["model_sha256"]
            and digest == manifest["sha256"]
        )
        receipts = [json.loads(f.read_text()) for f in (ROOT / "reports").glob("*/online_attempts/*.json")]
        review["full"] = dict(
            rows=len(q),
            official_reference=MEMBERS[0],
            sha256=digest,
            receipt_count=len(receipts),
            changed=int(((pred >= 0.5) != (members[0, q] >= 0.5)).sum()),
            largest_probability_difference=float(np.max(np.abs(pred - exported.probability))),
            identical_receipts=[r.get("submission_ref") for r in receipts if r["file_sha256"] == digest],
        )
    (REPORT / "release_review.json").write_text(json.dumps(review, indent=2) + "\n")
    print(
        [
            (n, d["all"]["real"]["net"], d["all"]["shuffled"]["net"])
            for n, d in review["history"]["alt"].items()
        ],
        review.get("full"),
        flush=True,
    )


if __name__ == "__main__":
    main()
