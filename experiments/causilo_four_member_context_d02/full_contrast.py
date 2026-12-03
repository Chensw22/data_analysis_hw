"""Use the full matched local/global log-odds contrast of the four-member Causilo model."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import ART, load_four_member

PARENT = "proposal_rank_first_four_member_cluster_exploratory"
VERSION = "rank_first_full_local_contrast"
NAME = "proposal_" + VERSION


def update(parent, local, ordinary):
    def odds(p):
        return logit(np.clip(p, 1e-7, 1 - 1e-7))
    return expit(odds(parent) + .5 * (odds(local) - odds(ordinary)))


def measure(y, old, new):
    before, after = (old >= .5) == y, (new >= .5) == y
    return dict(rows=len(y), fixed=int((after & ~before).sum()), harmed=int((before & ~after).sum()),
                net=int(after.sum() - before.sum()), log_loss_before=float(-np.log(np.where(y, old, 1-old)).mean()),
                log_loss_after=float(-np.log(np.where(y, new, 1-new)).mean()))


def run():
    ids, y, parent, known, later = load_four_member()
    n = len(y)
    with np.load(ART / "causilo_four_member_context_d02/aligned.npz") as local:
        np.testing.assert_array_equal(local["ids"], ids[:n])
        np.testing.assert_array_equal(local["known"], known)
        np.testing.assert_array_equal(local["updated"], parent[:n])
        new = update(parent[:n], local["cluster4"], local["ordinary4"])
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as design:
        np.testing.assert_array_equal(design["ids"], ids)
        folds = design["folds"][0, :n]
    scopes = {"all": known, "later": later, **{f"fold{k}": known & (folds == k) for k in range(5)}}
    validation = {name: measure(y[m], parent[:n][m], new[m]) for name, m in scopes.items()}
    eligible = validation["all"]["net"] > 0 and validation["later"]["net"] >= 0
    eligible &= sum(validation[f"fold{k}"]["net"] > 0 for k in range(5)) >= 3
    source = ART / PARENT / "prediction_packet.npz"
    with np.load(source) as actual:
        np.testing.assert_array_equal(actual["ids"], ids[n:])
        ordinary, local = actual["ordinary4"], actual["cluster4"]
    out = update(parent[n:], local, ordinary)
    changes = int(((parent[n:] >= .5) != (out >= .5)).sum())
    selection = dict(reference=59260190, version=VERSION, source_model_sha256=sha256(source),
                     rule="Apply the complete four-member local versus matched ordinary contrast instead of half. "
                          "Use the same verified full-fit source probabilities; the coefficient is fixed, "
                          "with no search or subgroup selection.",
                     validation=validation, test_changes=changes, eligible_to_export=bool(eligible and changes))
    report = ROOT / "reports/causilo_full_local_contrast_d03"
    report.mkdir(exist_ok=True)
    (report / "results.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(json.dumps(selection), flush=True)
    if not selection["eligible_to_export"]:
        return
    folder = ART / NAME
    folder.mkdir(exist_ok=True)
    packet = folder / "prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet, ids=ids[n:], parent=parent[n:], ordinary=ordinary, local=local)
    with np.load(packet) as saved:
        np.testing.assert_array_equal(saved["ids"], ids[n:])
        restored = update(saved["parent"], saved["local"], saved["ordinary"])
    np.testing.assert_array_equal(out, restored)
    csv = folder / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids[n:], Transported=out >= .5)).to_csv(csv, index=False)
    pd.DataFrame(dict(PassengerId=ids[n:], probability=out, reload_probability=restored)).to_csv(
        folder / "test_probabilities.csv", index=False)
    manifest = dict(**validate_submission(csv, ROOT / "data/official/test.csv"), version=VERSION,
                    training_rows=n, changed=changes, model_sha256=sha256(packet), reload_difference=0)
    frozen = ROOT / "reports" / NAME
    frozen.mkdir(exist_ok=True)
    for dest in (folder, frozen):
        for filename, data in (("manifest.json", manifest), ("selection.json", selection)):
            (dest / filename).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    run()
