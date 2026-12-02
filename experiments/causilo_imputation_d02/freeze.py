"""Freeze the five-draw query-only update over the scored cluster incumbent."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate import CausiloClassifier, OUT, RELEASE, REPORT, ROOT, adjust, as_features, load_manifest
from kaggle_workflow import validate_submission
from scored_context_incumbent import load_cluster

VERSION = "rank_first_query_imputation"
DEST = ROOT / "artifacts" / f"proposal_{VERSION}"
FROZEN = ROOT / "reports" / f"proposal_{VERSION}"
PACKET = DEST / "prediction_packet.npz"
DESIGN = OUT / "full_test_design.pkl"
LOCAL = REPORT / "all_folds_query_59258194.json"
CLUSTER = ROOT / "artifacts/proposal_rank_first_cluster_context/prediction_packet.npz"


def sha256(path):
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def fit():
    x, y, groups, ids = load_manifest()
    roster, labels, all_parent, _, _ = load_cluster()
    np.testing.assert_array_equal(ids, roster)
    np.testing.assert_array_equal(y, labels)
    assert x.shape == (12970, 15) and len(y) == 8693
    with DESIGN.open("rb") as file:
        q, t, qids, original, draws, checks = pickle.load(file)
    np.testing.assert_array_equal(q, np.arange(len(y), len(x)))
    np.testing.assert_array_equal(t, np.arange(len(y)))
    np.testing.assert_array_equal(qids, ids[q])
    assert not np.intersect1d(groups[t], groups[q]).size
    assert sha256(RELEASE / "model.safetensors") == "b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(3)
    model = CausiloClassifier(checkpoint_path=RELEASE / "model.safetensors", mode="light", max_context=2048,
                              random_state=441, device=device, use_kv_cache=True)
    model.fit(x.iloc[t], y[t])

    def predict(frame):
        return np.concatenate([model.predict_proba(frame.iloc[i:i + 96])[:, 1] for i in range(0, len(frame), 96)])

    native_x = x.iloc[q].reset_index(drop=True)
    pd.testing.assert_frame_equal(as_features(original, native_x), native_x)
    native = predict(native_x)
    with np.load(CLUSTER) as scored:
        np.testing.assert_array_equal(qids, scored["ids"])
        np.testing.assert_array_equal(native >= .5, scored["original"] >= .5)
        observed_native_difference = np.max(abs(native - scored["original"]))
    gap = original.isna().any(axis=1).to_numpy()
    assert gap.sum() == checks["missing"] and len(draws) == 5
    incomplete = np.flatnonzero(gap)
    sentinel = np.flatnonzero(~gap)[:16]
    chosen = np.r_[incomplete, sentinel]
    paired = np.empty((5, 2, len(incomplete)))
    sentinel_difference = 0.
    for j, both in enumerate(draws):
        for arm, completion in enumerate(both):
            completed = as_features(completion, native_x)
            pd.testing.assert_frame_equal(completed[~gap], native_x[~gap], check_dtype=False)
            assert not completed.isna().any().any()
            values = predict(completed.iloc[chosen])
            paired[j, arm] = values[:len(incomplete)]
            repeated = values[len(incomplete):]
            np.testing.assert_array_equal(repeated >= .5, native[sentinel] >= .5)
            sentinel_difference = max(sentinel_difference, float(np.max(abs(repeated - native[sentinel]))))
        print(f"Full fit draw {j+1}/5 complete", flush=True)
    assert np.isfinite(paired).all()
    temporary = PACKET.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, train_ids=ids[t], ids=qids, parent=all_parent[q], native=native,
                        missing=gap, paired_draws=paired, weight=.5, clip=1e-7, model_seed=441, imputation_seed=67209,
                        device=device, sentinel_difference=sentinel_difference, cpu_native_difference=observed_native_difference)
    temporary.replace(PACKET)


def verify():
    ids, y, full_parent, _, _ = load_cluster()
    with np.load(PACKET) as z:
        qids, parent, native, gap, draws = (z[key] for key in ("ids", "parent", "native", "missing", "paired_draws"))
        np.testing.assert_array_equal(qids, ids[len(y):])
        np.testing.assert_array_equal(z["train_ids"], ids[:len(y)])
        np.testing.assert_array_equal(parent, full_parent[len(y):])
        assert (z["weight"], z["clip"], z["model_seed"], z["imputation_seed"]) == (.5, 1e-7, 441, 67209)
        detail = {key: z[key].item() for key in ("device", "sentinel_difference", "cpu_native_difference")}
    assert draws.shape == (5, 2, int(gap.sum()))
    assert np.isfinite(draws).all() and ((draws >= 0) & (draws <= 1)).all()
    updated = np.tile(parent, (2, 1))
    for i, completed in enumerate(draws.mean(0)):
        updated[i, gap] = adjust(parent[gap], completed, native[gap])
    np.testing.assert_array_equal(updated[:, ~gap], np.tile(parent[~gap], (2, 1)))
    assert np.isfinite(updated).all()
    flips = (updated >= .5) != (parent >= .5)
    assert not flips[:, ~gap].any()
    local = json.loads(LOCAL.read_text())
    assert local["reference"] == "59258194"
    result = local["results"]["all"]["conditional_minus_native"]
    assert (result["rows"], result["repaired"], result["damaged"]) == (8532, 8, 1)
    outcome = pd.DataFrame({"PassengerId": qids, "Transported": updated[0] >= .5})
    csv = DEST / "submission.csv"
    probabilities = DEST / "test_probabilities.csv"
    if not csv.exists():
        outcome.to_csv(csv, index=False)
    pd.testing.assert_frame_equal(pd.read_csv(csv), outcome, check_dtype=False)
    if not probabilities.exists():
        pd.DataFrame({"PassengerId": qids, "probability": updated[0], "reload_probability": updated[0]}).to_csv(
            probabilities, index=False)
    reloaded = pd.read_csv(probabilities, float_precision="round_trip")
    np.testing.assert_array_equal(reloaded.PassengerId, qids)
    np.testing.assert_array_equal(reloaded.probability, updated[0])
    np.testing.assert_array_equal(reloaded.reload_probability, updated[0])
    checked = validate_submission(csv, ROOT / "data/official/test.csv")
    assert checked["valid"]
    sources = [ROOT / "data/official/train.csv", ROOT / "data/official/test.csv", RELEASE / "model.safetensors",
               RELEASE / "pin.json", CLUSTER, LOCAL, Path(__file__), Path(__file__).with_name("build.py"),
               Path(__file__).with_name("evaluate.py"), Path(__file__).with_name("replay_cluster.py"),
               ROOT / "complete_joint_manifest_fields_d01.py", ROOT / "paired_view_interactions_n28.py",
               ROOT / "experiments/lightpfn_d02/run.py", ROOT / "scored_context_incumbent.py"]
    manifest = {**checked, "version": VERSION, "changed": int(flips[0].sum()), "model_sha256": sha256(PACKET),
                "reload_difference": 0, "parent_submission_ref": "59258194", "training_rows": len(y),
                "source_sha256": {str(s.relative_to(ROOT)): sha256(s) for s in sources}}
    selection = {"version": VERSION, "imputation_draws": 5, "model_seed": 441, "imputation_seed": 67209,
                 "weight": .5, "clip": 1.e-7, "incomplete": int(gap.sum()), "complete": int((~gap).sum()),
                 "complete_changes": int(flips[0, ~gap].sum()), "marginal_changes": int(flips[1].sum()),
                 "shared_changes": int((flips[0] & flips[1]).sum()), "conditional_only": int((flips[0] & ~flips[1]).sum()),
                 "marginal_only": int((flips[1] & ~flips[0]).sum()), "false_to_true": int((flips[0] & (updated[0] >= .5)).sum()),
                 "true_to_false": int((flips[0] & (updated[0] < .5)).sum()), "validation": local["results"], **detail,
                 "method": "Fit the unaltered 15-field Causilo light model on every official labelled booking. "
                           "Average five query-only conditional imputations, apply half their log-odds difference "
                           "from the native missing-field prediction to the scored parent. Copy complete rows exactly."}
    for folder in (DEST, FROZEN):
        for filename, value in (("manifest.json", manifest), ("selection.json", selection)):
            path = folder / filename
            if path.exists():
                assert value == json.loads(path.read_text()), path
            else:
                path.write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps({key: selection[key] for key in ("incomplete", "complete", "complete_changes", "shared_changes",
                     "conditional_only", "marginal_only", "false_to_true", "true_to_false", "sentinel_difference")} |
                     {key: manifest[key] for key in ("sha256", "model_sha256", "changed")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True)
    FROZEN.mkdir(exist_ok=True)
    if not args.verify_only and not PACKET.exists():
        fit()
    verify()
