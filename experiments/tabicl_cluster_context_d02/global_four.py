"""Replace half of the scored global Causilo signal with full-context four-view TabICL."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison, load_validation
from experiments.tabicl_cluster_context_d02 import four_members as four
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import ART, load_four_member, verified_packet

TAG = "global_four_tabicl_d03"
OUT = ART / TAG
REPORT = ROOT / "reports" / TAG
VERSION = "rank_first_global_four_tabicl"


def predict(tag, x, y, ids, groups, train, query):
    assert not np.intersect1d(groups[train], groups[query]).size
    file = OUT / f"{tag}.npz"
    if not file.exists():
        model = four.TabICLClassifier(n_estimators=4, model_path=four.WEIGHT, checkpoint_version=four.WEIGHT.name,
                                      allow_auto_download=False, device="cpu", batch_size=1, random_state=441,
                                      n_jobs=1, kv_cache=False, use_amp=False, use_fa3=False)
        model.fit(x.iloc[train], y[train])
        p = model.predict_proba(x.iloc[query])[:, 1].astype(float)
        assert np.isfinite(p).all()
        np.savez_compressed(file, ids=ids[query], support=ids[train], labels=y[train], p=p)
    with np.load(file) as z:
        np.testing.assert_array_equal(z["ids"], ids[query])
        np.testing.assert_array_equal(z["support"], ids[train])
        np.testing.assert_array_equal(z["labels"], y[train])
        return z["p"]


def freeze(ids, parent, old, new, evidence):
    candidate = ART / f"proposal_{VERSION}"
    signed = ROOT / "reports" / f"proposal_{VERSION}"
    for folder in (candidate, signed):
        folder.mkdir(exist_ok=True)
    packet = candidate / "prediction_packet.npz"
    probability = replay(parent, old, new, .5, 1e-7)
    if not packet.exists():
        np.savez_compressed(packet, ids=ids, parent=parent, causilo=old, tabicl=new, weight=.5, clip=1e-7)
    with np.load(packet) as z:
        np.testing.assert_array_equal(ids, z["ids"])
        restored = replay(z["parent"], z["causilo"], z["tabicl"], z["weight"].item(), z["clip"].item())
    np.testing.assert_array_equal(probability, restored)
    csv = candidate / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids, Transported=restored >= .5)).to_csv(csv, index=False)
    pd.DataFrame(dict(PassengerId=ids, probability=probability, reload_probability=restored)).to_csv(
        candidate / "test_probabilities.csv", index=False)
    manifest = dict(**validate_submission(csv, ROOT / "data/official/test.csv"), version=VERSION,
                    training_rows=8693, changed=int(((parent>=.5)!=(probability>=.5)).sum()),
                    model_sha256=sha256(packet), reload_difference=0)
    assert manifest["valid"]
    for folder in (candidate, signed):
        for name, data in (("manifest", manifest), ("selection", dict(evidence, version=VERSION))):
            (folder / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")


def main():
    ids, y, parent, known, later = load_four_member()
    x, labels, groups, roster = four.load_manifest()
    np.testing.assert_array_equal(ids, roster)
    np.testing.assert_array_equal(y, labels)
    assert sha256(four.WEIGHT) == "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
    for col in x.select_dtypes(include=["string", "object"]):
        x[col] = x[col].astype(object).where(x[col].notna(), np.nan)
    n = len(y)
    _, old, _, _ = load_validation(ids, y, known)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        fold, reserved = z["folds"][0,:n], z["reserved"][:n]
    p = np.full(n, np.nan)
    report = dict(reference=59260190, folds={}, method="Half the global four-member TabICL versus default four-member Causilo log-odds difference on identical complete reference training bookings.",
                  pilot="Stop after folds 4 and 0 if net is below -4. Freeze only if net is positive across all five booking folds.")
    for k in (4, 0, 1, 2, 3, "full"):
        if k == "full":
            query = np.arange(n, len(ids))
            new = predict(k, x, y, ids, groups, np.arange(n), query)
            packet, _ = verified_packet("proposal_rank_first_causilo_default", "prediction_packet.npz", "59254533", "0.83048")
            with np.load(packet) as z:
                np.testing.assert_array_equal(z["ids"], ids[query])
                freeze(ids[query], parent[query], z["raw"], new, report)
            report["status"] = "frozen"
        else:
            train = np.flatnonzero(~reserved & (fold != k))
            query = np.flatnonzero(known & (fold == k))
            new = predict(f"fold{k}", x, y, ids, groups, train, query)
            p[query] = replay(parent[query], old[query], new, .5, 1e-7)
            take = np.isfinite(p)
            report["folds"][str(k)] = dict(raw=comparison(y[query], old[query], new),
                                           champion=comparison(y[query], parent[query], p[query]))
            report["overall"] = comparison(y[take], parent[:n][take], p[take])
            report["later"] = comparison(y[later], parent[:n][later], p[later])
            if k == 3:
                np.testing.assert_array_equal(take, known)
            if (k == 0 and report["overall"]["net"] < -4) or (k == 3 and report["overall"]["net"] <= 0):
                report["status"] = "retired"
        (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(k, report["overall"], flush=True)
        if report.get("status") == "retired":
            break


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    four.torch.set_num_threads(2)
    four.torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        main()
