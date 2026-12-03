"""Test whether the pretrained row representation adds predictive information to raw tree inputs."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.catboost_single_missing_d03.run import CATEGORIES, fit, paired_delta
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_row_representation_d03 import run as native
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import load_four_member

TAG = "tabicl_tree_readout_d03"
OUT = ROOT / "artifacts" / TAG
REPORT = ROOT / "reports" / TAG
VERSION = "rank_first_tabicl_tree_readout"


def forecast(tag, x, tree, y, groups, ids, train, query):
    geometry = native.OUT / f"{tag}_geometry.npz"
    with np.load(geometry) as source:
        anchor = source["anchor"]
        np.testing.assert_array_equal(source["train"], train)
        np.testing.assert_array_equal(source["query"], query)
    # The column encoder sees the anchor labels. Keep entire anchor bookings out
    # of the tree training population so its features use other bookings' labels.
    fit_rows = train[~np.isin(groups[train], groups[anchor])]
    assert not np.intersect1d(groups[train], groups[query]).size and np.isin(anchor, train).all()
    rows = np.r_[fit_rows, query]
    path = OUT / f"{tag}.npz"
    if not path.exists():
        encoder = native.estimator(1, "repr")
        encoder.fit(x.iloc[anchor], y[anchor])
        representations = native.representations(encoder, x, rows)
        projection = PCA(n_components=32, svd_solver="randomized", random_state=441)
        projection.fit(representations[:len(fit_rows)])
        components = projection.transform(representations)
        base = tree.iloc[rows].reset_index(drop=True)
        projected = pd.DataFrame(components, columns=[f"row_pc_{i}" for i in range(32)])
        extended = pd.concat([base, projected], axis=1)
        train_pos = np.arange(len(fit_rows))
        raw = fit(base, y[fit_rows], train_pos).predict_proba(base.iloc[len(fit_rows):])[:, 1]
        aug = fit(extended, y[fit_rows], train_pos).predict_proba(extended.iloc[len(fit_rows):])[:, 1]
        np.savez_compressed(path, raw=raw, augmented=aug, train=fit_rows, anchor=anchor, query=query,
                            ids=ids[query], geometry_sha=sha256(geometry), variance=projection.explained_variance_ratio_.sum())
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved["train"], fit_rows)
        np.testing.assert_array_equal(saved["anchor"], anchor)
        np.testing.assert_array_equal(saved["ids"], ids[query])
        np.testing.assert_array_equal(saved["query"], query)
        assert saved["geometry_sha"].item() == sha256(geometry)
        return saved["raw"], saved["augmented"], len(fit_rows)


def freeze(ids, parent, raw, augmented, result, report):
    folder = ROOT / "artifacts" / f"proposal_{VERSION}"
    signed = ROOT / "reports" / f"proposal_{VERSION}"
    for target in (folder, signed):
        target.mkdir(exist_ok=True)
    packet = folder / "prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet, ids=ids, parent=parent, raw=raw, augmented=augmented)
    with np.load(packet) as data:
        np.testing.assert_array_equal(ids, data["ids"])
        replay = paired_delta(data["parent"], data["augmented"], data["raw"])
    np.testing.assert_array_equal(result, replay)
    csv = folder / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids, Transported=replay >= .5)).to_csv(csv, index=False)
    pd.DataFrame(dict(PassengerId=ids, probability=result, reload_probability=replay)).to_csv(
        folder / "test_probabilities.csv", index=False)
    manifest = dict(**validate_submission(csv, ROOT / "data/official/test.csv"), version=VERSION,
                    model_sha256=sha256(packet), reload_difference=0, changed=int(((replay>=.5)!=(parent>=.5)).sum()))
    assert manifest["valid"]
    for target in (folder, signed):
        for name, value in (("manifest", manifest), ("selection", dict(report, version=VERSION))):
            (target / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n")


def main():
    ids, y, parent, known, late = load_four_member()
    x, labels, groups, roster = native.four.load_manifest()
    np.testing.assert_array_equal(ids, roster)
    np.testing.assert_array_equal(y, labels)
    assert sha256(native.four.WEIGHT)=="bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
    tree = x.copy()
    for col in CATEGORIES:
        tree[col] = tree[col].fillna("__MISSING__").astype(str)
        x[col] = x[col].astype(object).where(x[col].notna(), np.nan)
    n = len(y)
    with np.load(native.ART / "dec02_three_action_repair_policy/design.npz") as d:
        folds, reserved = d["folds"][0, :n], d["reserved"][:n]
    result = np.full(n, np.nan)
    report = dict(reference=59260190, folds={}, correction="Half log-odds difference between raw+32 TabICL PCs and raw-only CatBoost, fit on identical nonanchor bookings.",
                  pilot="Evaluate the later fold and fold 0. Continue unless combined net falls below -4. Freeze only for positive total net on five folds.")
    for k in (4, 0, 1, 2, 3, "full"):
        if k == "full":
            rows = np.arange(n, len(ids))
            raw, augmented, count = forecast(k, x, tree, y, groups, ids, np.arange(n), rows)
            report["fit_full"] = count
            freeze(ids[rows], parent[rows], raw, augmented, paired_delta(parent[rows], augmented, raw), report)
            report["status"] = "frozen"
        else:
            train = np.flatnonzero(~reserved & (folds != k))
            rows = np.flatnonzero(known & (folds == k))
            raw, augmented, count = forecast(f"fold{k}", x, tree, y, groups, ids, train, rows)
            result[rows] = paired_delta(parent[rows], augmented, raw)
            scored = np.isfinite(result)
            report["folds"][str(k)] = dict(tree_training_rows=count, tree=comparison(y[rows], raw, augmented),
                                           champion=comparison(y[rows], parent[rows], result[rows]))
            report["all"] = comparison(y[scored], parent[:n][scored], result[scored])
            report["later"] = comparison(y[late], parent[:n][late], result[late])
            if k == 3:
                np.testing.assert_array_equal(scored, known)
            if (k == 0 and report["all"]["net"] < -4) or (k == 3 and report["all"]["net"] <= 0):
                report["status"] = "retired"
        (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(k, report["all"], flush=True)
        if report.get("status") == "retired":
            break


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    native.four.torch.set_num_threads(1)
    native.four.torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        main()
