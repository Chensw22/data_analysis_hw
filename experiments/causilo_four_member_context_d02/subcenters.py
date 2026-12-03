"""Test whether splitting each of the six query regions improves four-member retrieval."""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_cluster_context_d02 import run as geometry
from experiments.causilo_four_member_context_d02 import run as original
from experiments.causilo_four_member_context_d02.wider_pool import combine, export
from scored_context_incumbent import load_four_member

STUDY = "causilo_subcenters_d03"
ART = ROOT / "artifacts" / STUDY
REPORT = ROOT / "reports" / STUDY


def coordinates(x, train):
    numeric = x.drop(columns=geometry.CATEGORICAL).copy()
    numeric[geometry.SPENDING] = np.log1p(numeric[geometry.SPENDING])
    missing = numeric.isna().to_numpy(dtype=float)
    values = SimpleImputer(strategy="median").fit(numeric.iloc[train]).transform(numeric)
    scaled = StandardScaler().fit(values[train]).transform(values)
    categorical = x[geometry.CATEGORICAL].astype("string").fillna("?").to_numpy(str)
    levels = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(categorical[train])
    return np.column_stack((scaled, missing, levels.transform(categorical)))


def score(x, groups, train, query, prefix):
    assert not np.intersect1d(groups[train], groups[query]).size
    values = coordinates(x, train)
    parent = KMeans(n_clusters=6, n_init=10, random_state=441, algorithm="lloyd").fit(values[train])
    assignment = parent.predict(values[query])
    result = np.full(len(query), np.nan)
    overlap = []
    for c in range(6):
        members = train[parent.labels_ == c]
        indices = np.flatnonzero(assignment == c)
        with np.load(original.OUT / f"{prefix}_cluster{c}.npz") as saved:
            np.testing.assert_array_equal(saved["query"], query[indices])
            prior = saved["train"]
        # Keep the original population of potential support passengers. Only the center used
        # for selecting a context changes, and each of the twelve contexts has 2048 labels.
        child = KMeans(n_clusters=2, n_init=10, random_state=441, algorithm="lloyd").fit(values[members])
        branches = child.predict(values[query[indices]]) if len(indices) else np.empty(0, dtype=int)
        distance = child.transform(values[train])
        for b in range(2):
            where = indices[branches == b]
            selected = np.sort(train[np.argsort(distance[:, b], kind="stable")[:2048]])
            overlap.append(int(np.intersect1d(selected, prior).size))
            result[where] = original.predict(selected, query[where], ART / f"{prefix}_{c}_{b}.npz")
    assert np.isfinite(result).all()
    return result, overlap


def main():
    for d in (ART, REPORT):
        d.mkdir(exist_ok=True)
    ids, y, parent, known, later = load_four_member()
    x, truth, groups, roster = original.load_manifest()
    np.testing.assert_array_equal(ids, roster)
    np.testing.assert_array_equal(y, truth)
    n = len(y)
    with np.load(original.BANK / "design.npz") as layout, np.load(original.OUT / "aligned.npz") as old:
        np.testing.assert_array_equal(layout["ids"], ids)
        np.testing.assert_array_equal(old["known"], known)
        folds, reserved = layout["folds"][0, :n], layout["reserved"][:n]
        narrow = old["cluster4"]
    report = dict(reference=59260190, rule="Split each frozen parent region into two using training-only KMeans. "
                  "Use 2048 nearest training passengers per child, seed 441 and four members. "
                  "Replace the original conditional term at its deployed one-half log-odds weight.",
                  gate="Expand if the two pilot folds improve in total and the later fold does not deteriorate. "
                  "Export when at least three of five folds improve, the later fold is nonnegative and the total is positive.",
                  folds={}, status="running")
    dest = REPORT / "results.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    for k in (4, 0, 1, 2, 3):
        train = np.flatnonzero(~reserved & (folds != k))
        query = np.flatnonzero(known & (folds == k))
        if k == 4:
            np.testing.assert_array_equal(query, np.flatnonzero(later))
        new, overlap = score(x, groups, train, query, f"fold{k}")
        revised = combine(parent[query], new, narrow[query])
        all_rows = np.ones(len(query), dtype=bool)
        report["folds"][k] = dict(
            vs_best=original.metrics(y[query], parent[query], revised, all_rows),
            raw=original.metrics(y[query], narrow[query], new, all_rows), support_overlap=overlap)
        gains = [f["vs_best"]["net"] for f in report["folds"].values()]
        if k == 0 and (sum(gains) <= 0 or gains[0] < 0):
            report["status"] = "stopped_after_pilot"
        if k == 3:
            report["status"] = "eligible" if sum(gains) > 0 and sum(g > 0 for g in gains) >= 3 else "no_release"
        dest.write_text(json.dumps(report, indent=2) + "\n")
        if report["status"] == "stopped_after_pilot":
            return
    if report["status"] == "eligible":
        train, query = np.arange(n), np.arange(n, len(ids))
        new, _ = score(x, groups, train, query, "full")
        with np.load(ROOT / "artifacts/proposal_rank_first_four_member_cluster_exploratory/prediction_packet.npz") as fixed:
            manifest = export(ids[n:], train, parent[n:], new, fixed["cluster4"], report,
                              version="rank_first_subcenters")
        report["export"] = manifest
        dest.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
