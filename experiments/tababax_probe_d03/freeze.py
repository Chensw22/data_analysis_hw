"""Replay the pre-specified eight-member difference on the 4,277 official test rows."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import load_representation

VERSION = "rank_first_tababax_eight_delta"
ART = ROOT / "artifacts"
REPORT = ROOT / "reports"
STUDY = ART / "tababax_probe_d03"
STUDY_REPORT = REPORT / STUDY.name


def main():
    ids, y, parent, _, _ = load_representation()
    n = len(y)
    assert (n, len(ids) - n) == (8693, 4277)
    q = np.arange(n, len(ids))
    files = [
        ART / "tabicl_cluster_context_d02/full_ordinary.npz",
        ART / "tabicl_eight_view_d03/full_ordinary.npz",
        STUDY / "full_tababax_8.npz",
    ]
    with np.load(files[0]) as context, np.load(files[1]) as control, np.load(files[2]) as alternative:
        assert str(control["source_hash"]) == sha256(files[0])
        assert int(control["members"]) == 8 and str(control["device"]) == "cpu"
        np.testing.assert_array_equal(control["query"], q)
        np.testing.assert_array_equal(alternative["query"], q)
        np.testing.assert_array_equal(context["ask"], q)
        np.testing.assert_array_equal(context["query_ids"], ids[q])
        np.testing.assert_array_equal(alternative["query_ids"], ids[q])
        support = context["support"]
        assert len(support) == len(np.unique(support)) == 2048
        assert int(support.max()) < n
        np.testing.assert_array_equal(alternative["support"], support)
        np.testing.assert_array_equal(alternative["support_ids"], ids[support])
        np.testing.assert_array_equal(context["support_ids"], ids[support])
        np.testing.assert_array_equal(context["support_labels"], y[support])
        assert not {i[:4] for i in ids[support]} & {i[:4] for i in ids[q]}
        ordinary, expert = control["p"], alternative["p"]
    weight, clip = .5, .001
    official = replay(parent[q], ordinary, expert, weight, clip)
    assert np.isfinite(official).all() and np.all((official > 0) & (official < 1))
    name = "proposal_" + VERSION
    dest = ART / name
    doc = REPORT / name
    for folder in (dest, doc):
        folder.mkdir(exist_ok=True)
    packet = dest / "prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet, ids=ids[q], parent=parent[q], tabicl8=ordinary, tababax8=expert,
                            support_ids=ids[support], weight=weight, clip=clip)
    with np.load(packet) as z:
        for key, v in (("ids", ids[q]), ("parent", parent[q]), ("tabicl8", ordinary), ("tababax8", expert),
                       ("support_ids", ids[support])):
            np.testing.assert_array_equal(z[key], v)
        restored = replay(z["parent"], z["tabicl8"], z["tababax8"], float(z["weight"]), float(z["clip"]))
    np.testing.assert_array_equal(restored, official)
    csv = dest / "submission.csv"
    predicted = official >= .5
    pd.DataFrame(dict(PassengerId=ids[q], Transported=predicted)).to_csv(csv, index=False)
    pfile = dest / "test_probabilities.csv"
    pd.DataFrame(dict(PassengerId=ids[q], probability=official, reload_probability=restored)).to_csv(pfile, index=False)
    read = pd.read_csv(pfile, float_precision="round_trip")
    np.testing.assert_array_equal(read.PassengerId, ids[q])
    np.testing.assert_array_equal(read.probability, official)
    np.testing.assert_array_equal(read.reload_probability, restored)
    np.testing.assert_array_equal(pd.read_csv(csv).Transported, predicted)
    checks = validate_submission(csv, ROOT / "data/official/test.csv")
    receipts = [json.loads(f.read_text()) for f in REPORT.glob("*/online_attempts/*.json")]
    matches = [r.get("submission_ref") for r in receipts if r.get("file_sha256") == checks["sha256"]]
    changed = predicted != (parent[q] >= .5)
    counts = dict(changed=int(changed.sum()), false_to_true=int((changed & predicted).sum()),
                  true_to_false=int((changed & ~predicted).sum()), existing_submission_refs=matches)
    results = json.loads((STUDY_REPORT / "results_8_all.json").read_text())
    assert results["n_estimators"] == 8 and results["reference_id"] == "59298023"
    selection = dict(version=VERSION, parent_submission_ref="59298023", weight=weight, clip=clip,
                     method="Add half the difference between eight-member TabAbax and TabICLv2 log odds to the scored "
                            "parent, with 2048 identical context passengers sampled from each split's training pool.",
                     limitation="Exploratory evidence on previously used disjoint-booking folds. Parent log loss "
                                "increased despite four of five folds improving threshold accuracy.",
                     validation=results, test=counts, training_pool=n, support_size=2048,
                     release=json.loads((STUDY_REPORT / "release.json").read_text()),
                     source_sha256={str(f.relative_to(ROOT)): sha256(f) for f in files + [Path(__file__),
                                    Path(__file__).with_name("run.py"), STUDY_REPORT / "results_8_all.json"]})
    manifest = dict(**checks, version=VERSION, training_rows=n, parent_submission_ref="59298023",
                    changed=counts["changed"], model_sha256=sha256(packet), reload_difference=0)
    for folder in (dest, doc):
        for filename, data in (("manifest.json", manifest), ("selection.json", selection)):
            (folder / filename).write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(dict(manifest=manifest, test=counts)), flush=True)


if __name__ == "__main__":
    main()
