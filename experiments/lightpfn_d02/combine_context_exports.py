"""Combine the two fitted context adjustments to the scored Causilo ensemble."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from kaggle_workflow import sha256, validate_submission
from scored_causilo_incumbent import ART, load

ANCHOR = "proposal_rank_first_causilo_incumbent"
SPENDING = "proposal_rank_first_spending_context"
CLUSTER = "proposal_rank_first_cluster_context"
VERSION = "rank_first_combined_context"


def replay(anchor, spending, cluster):
    # Each candidate already includes the incumbent. Remove its second contribution.
    def odds(x):
        return logit(np.clip(x, 1e-7, 1 - 1e-7))

    return expit(odds(spending) + odds(cluster) - odds(anchor))


def verified_export(name, ids):
    root = ART / name
    manifest = json.loads((ROOT / "reports" / name / "manifest.json").read_text())
    assert manifest["sha256"] == sha256(root / "submission.csv")
    frame = pd.read_csv(root / "test_probabilities.csv", float_precision="round_trip")
    submission = pd.read_csv(root / "submission.csv")
    np.testing.assert_array_equal(frame.PassengerId, ids)
    np.testing.assert_array_equal(submission.PassengerId, ids)
    np.testing.assert_array_equal(frame.probability >= .5, submission.Transported)
    np.testing.assert_array_equal(frame.probability, frame.reload_probability)
    return frame.probability.to_numpy(), manifest["sha256"]


def run():
    ids, y, anchor, known, later = load()
    n = len(y)
    with np.load(ART / "causilo_spending_context_full.npz") as saved:
        np.testing.assert_array_equal(ids, saved["ids"])
        spending = saved["revised"][:n]
    with np.load(ART / "causilo_cluster_context_d02/aligned.npz") as saved:
        np.testing.assert_array_equal(ids[:n], saved["ids"])
        np.testing.assert_array_equal(known, saved["evaluated"])
        cluster = saved["half_delta"]
    local = replay(anchor[:n], spending, cluster)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as design:
        np.testing.assert_array_equal(design["ids"], ids)
        folds = design["folds"][0, :n]
    metrics = {}
    for name, base in (("incumbent", anchor[:n]), ("spending", spending), ("cluster", cluster)):
        changed = (base >= .5) != (local >= .5)
        correct = (local >= .5) == y
        scopes = {"all": known, "later": later, **{f"fold{i}": known & (folds == i) for i in range(5)}}
        metrics[name] = {k: dict(fixed=int((s & changed & correct).sum()), harmed=int((s & changed & ~correct).sum()))
                         for k, s in scopes.items()}
    test = ids[n:]
    inputs, hashes = {}, {}
    for key, proposal in (("anchor", ANCHOR), ("spending", SPENDING), ("cluster", CLUSTER)):
        inputs[key], hashes[proposal] = verified_export(proposal, test)
    np.testing.assert_allclose(anchor[n:], inputs["anchor"], rtol=0, atol=1e-12)
    folder = ART / f"proposal_{VERSION}"
    report = ROOT / "reports" / f"proposal_{VERSION}"
    folder.mkdir(exist_ok=True)
    report.mkdir(exist_ok=True)
    packet = folder / "context_inputs.npz"
    if not packet.exists():
        np.savez_compressed(packet, ids=test, **inputs)
    probability = replay(**inputs)
    with np.load(packet) as saved:
        np.testing.assert_array_equal(saved["ids"], test)
        reloaded = replay(**{key: saved[key] for key in inputs})
    np.testing.assert_array_equal(reloaded, probability)
    prediction = probability >= .5
    pd.DataFrame(dict(PassengerId=test, probability=probability, reload_probability=reloaded)).to_csv(folder / "test_probabilities.csv", index=False)
    csv = folder / "submission.csv"
    pd.DataFrame(dict(PassengerId=test, Transported=prediction)).to_csv(csv, index=False)
    selection = dict(version=VERSION, reference=59254610, component_submission_hashes=hashes,
                     rule="Add both prespecified half-log-odds adjustments to the common scored anchor. "
                          "Combination evaluated on reused out-of-booking predictions before either component received a public score.",
                     validation=metrics,
                     actual_changes={k: int(((v >= .5) != prediction).sum()) for k, v in inputs.items()})
    manifest = dict(**validate_submission(csv, ROOT / "data/official/test.csv"), version=VERSION, training_rows=n,
                    model_sha256=sha256(packet), reload_difference=0)
    for dest in (folder, report):
        for filename, data in (("selection.json", selection), ("manifest.json", manifest)):
            (dest / filename).write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(selection), flush=True)


if __name__ == "__main__":
    run()
