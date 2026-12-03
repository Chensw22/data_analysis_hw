"""Apply the fitted bill-conditioned Causilo contrast to the scored representation forecast."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import ART, load_four_member, load_representation

VERSION = "rank_first_representation_spending"
SPENDING = "proposal_rank_first_spending_context"


def main():
    ids, y, base, known, later = load_representation()
    n = len(y)
    _, _, parent, _, _ = load_four_member()
    raw = ART / SPENDING / "prediction_packet.npz"
    metadata = json.loads((ROOT / "reports" / SPENDING / "manifest.json").read_text())
    assert sha256(raw) == metadata["model_sha256"]
    with np.load(raw) as z:
        np.testing.assert_array_equal(z["ids"], ids[n:])
        old_test, new_test = z["pooled"], z["specialist"]
        source_test = replay(z["champion"], old_test, new_test, .5, .001)
    submitted = pd.read_csv(ART / SPENDING / "submission.csv")
    np.testing.assert_array_equal(submitted.PassengerId, ids[n:])
    np.testing.assert_array_equal(submitted.Transported, source_test >= .5)
    data = ART / "causilo_spending_context_full.npz"
    source = json.loads((ROOT / "reports" / SPENDING / "selection.json").read_text())
    assert sha256(data) == source["source_files_sha256"]["full_validation_packet"]
    with np.load(data) as z:
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(replay(z["anchor"], z["pooled"], z["conditional"], .5, .001), z["revised"])
        old, new = np.r_[z["pooled"][:n], old_test], np.r_[z["conditional"][:n], new_test]
    out = replay(base, old, new, .5, .001)
    alternative = replay(parent, old, new, .5, .001)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        folds = z["folds"][0, :n]
    masks = {"all": known, "later": later, **{f"fold{k}": known & (folds == k) for k in range(5)}}
    stats = {key: {scope: comparison(y[m], reference[:n][m], proposed[:n][m]) for scope,m in masks.items()}
             for key, reference, proposed in (("vs_representation", base, out), ("vs_four_member", parent, out),
                                              ("control_without_representation", parent, alternative))}
    changed = int(((base[n:] >= .5) != (out[n:] >= .5)).sum())
    results = dict(version=VERSION, reference=59298023, control=59260190, results=stats, changed=changed,
                   method="Transfer the existing full four-member Causilo contrast between bill-conditioned and pooled fits to the four-view TabICL row-representation forecast. Keep the original half-log-odds coefficient and clipping interval.",
                   spending_packet_sha256=sha256(raw), spending_validation_sha256=sha256(data))
    out_report = ROOT / "reports/tabicl_row_representation_d03/spending_context.json"
    out_report.write_text(json.dumps(results, indent=2) + "\n")
    print(changed, {k: (v["all"]["net"], v["later"]["net"]) for k, v in stats.items()})
    if not changed or stats["vs_representation"]["all"]["net"] <= 0 or stats["vs_representation"]["later"]["net"] < 0:
        return
    directory = ART / f"proposal_{VERSION}"
    signed = ROOT / "reports" / f"proposal_{VERSION}"
    for folder in (directory, signed):
        folder.mkdir(exist_ok=True)
    packet = directory / "prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet, ids=ids[n:], base=base[n:], ordinary=old_test, conditioned=new_test,
                            clip=.001, weight=.5)
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"], ids[n:])
        restored = replay(z["base"], z["ordinary"], z["conditioned"], z["weight"].item(), z["clip"].item())
    np.testing.assert_array_equal(restored, out[n:])
    csv = directory / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids[n:], Transported=restored>=.5)).to_csv(csv, index=False)
    pd.DataFrame(dict(PassengerId=ids[n:], probability=out[n:], reload_probability=restored)).to_csv(
        directory / "test_probabilities.csv", index=False)
    manifest = dict(**validate_submission(csv, ROOT / "data/official/test.csv"), version=VERSION,
                    training_rows=n, model_sha256=sha256(packet), changed=changed, reload_difference=0)
    assert manifest["valid"]
    for folder in (directory, signed):
        for filename, record in (("manifest", manifest), ("selection", results)):
            (folder / f"{filename}.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
