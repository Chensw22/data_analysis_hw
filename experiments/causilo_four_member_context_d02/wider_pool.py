"""Vary only the pool of local demonstrations available to the four ensemble members."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_four_member_context_d02 import run as previous
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import load_four_member

NAME = "causilo_wider_pool_d03"
ART = ROOT / "artifacts" / NAME
REPORT = ROOT / "reports" / NAME
LIMIT = 4096


def broaden(x, groups, train, query, prefix):
    assert len(train) >= LIMIT and not np.isin(groups[train], groups[query]).any()
    distances, assignment = previous.distances(x, train, query)
    result = np.full(len(query), np.nan)
    for c in range(previous.K):
        ranking = np.argsort(distances[:, c], kind="stable")
        where = assignment == c
        with np.load(previous.OUT / f"{prefix}_cluster{c}.npz") as old:
            np.testing.assert_array_equal(old["query"], query[where])
            np.testing.assert_array_equal(old["train"], np.sort(train[ranking[:previous.LIMIT]]))
        result[where] = previous.predict(np.sort(train[ranking[:LIMIT]]), query[where], ART / f"{prefix}_cluster{c}.npz")
    assert np.isfinite(result).all()
    return result


def combine(parent, wide, narrow):
    def odds(p):
        return logit(np.clip(p, previous.CLIP, 1 - previous.CLIP))
    return expit(odds(parent) + .5 * (odds(wide) - odds(narrow)))


def export(ids, train, base, new, old, evidence, *, version="rank_first_wider_pool"):
    source = ROOT / "artifacts/proposal_rank_first_four_member_cluster_exploratory/prediction_packet.npz"
    with np.load(source) as z:
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(z["cluster4"], old)
    archive = ROOT / "artifacts" / ("proposal_" + version)
    report = ROOT / "reports" / ("proposal_" + version)
    for d in (archive, report):
        d.mkdir(exist_ok=True)
    packet = archive / "prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet, ids=ids, parent=base, wider=new, narrow=old)
    probability = combine(base, new, old)
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"], ids)
        reloaded = combine(z["parent"], z["wider"], z["narrow"])
    np.testing.assert_array_equal(probability, reloaded)
    csv = archive / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids, Transported=probability >= .5)).to_csv(csv, index=False)
    pd.DataFrame(dict(PassengerId=ids, probability=probability, reload_probability=reloaded)).to_csv(
        archive / "test_probabilities.csv", index=False)
    manifest = dict(**validate_submission(csv, ROOT / "data/official/test.csv"), version=version,
                    training_rows=len(train), changed=int(((probability >= .5) != (base >= .5)).sum()),
                    model_sha256=sha256(packet), parent_model_sha256=sha256(source), reload_difference=0)
    selection = dict(version=version, **evidence)
    for d in (archive, report):
        for file, content in (("manifest.json", manifest), ("selection.json", selection)):
            (d / file).write_text(json.dumps(content, indent=2) + "\n")
    return manifest


def run():
    ART.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    ids, y, parent, known, later = load_four_member()
    x, truth, groups, roster = previous.load_manifest()
    np.testing.assert_array_equal(roster, ids)
    np.testing.assert_array_equal(truth, y)
    n = len(y)
    with np.load(previous.BANK / "design.npz") as z:
        fold, reserved = z["folds"][0, :n], z["reserved"][:n]
    with np.load(previous.OUT / "aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids[:n])
        np.testing.assert_array_equal(z["known"], known)
        narrow = z["cluster4"]
    result = dict(reference=59260190, pool_size=LIMIT, support_per_member=previous.LIMIT,
                  method="Four members each sample 2048 from the nearest 4096 to the original center. "
                         "Replace the scored half-strength 2048-cluster term with the wider term.",
                  gate="Test folds 4 and 0 first. Expand if the combined net gain is positive and the later fold "
                       "does not lose correct predictions. Freeze only on a positive total, at least three positive "
                       "folds, and a nonnegative later fold.", folds={}, status="running")
    report_path = REPORT / "results.json"
    report_path.write_text(json.dumps(result, indent=2) + "\n")
    for k in [4, 0, 1, 2, 3]:
        train = np.flatnonzero(~reserved & (fold != k))
        query = np.flatnonzero(known & (fold == k))
        if k == 4:
            np.testing.assert_array_equal(query, np.flatnonzero(later))
        p = broaden(x, groups, train, query, f"fold{k}")
        new = combine(parent[query], p, narrow[query])
        score = lambda a, b: previous.metrics(y[query], a, b, np.ones(len(query), dtype=bool))
        result["folds"][str(k)] = dict(vs_best=score(parent[query], new), raw=score(narrow[query], p))
        print("fold", k, result["folds"][str(k)], flush=True)
        gains = [entry["vs_best"]["net"] for entry in result["folds"].values()]
        if k == 0 and (sum(gains) <= 0 or gains[0] < 0):
            result["status"] = "stopped_after_pilot"
        elif k == 3:
            result["status"] = "eligible" if sum(gains) > 0 and sum(v > 0 for v in gains) >= 3 else "no_release"
        report_path.write_text(json.dumps(result, indent=2) + "\n")
        if result["status"] == "stopped_after_pilot":
            break
    if result["status"] == "eligible":
        train, query = np.arange(n), np.arange(n, len(ids))
        wide = broaden(x, groups, train, query, "full")
        with np.load(ROOT / "artifacts/proposal_rank_first_four_member_cluster_exploratory/prediction_packet.npz") as z:
            manifest = export(ids[n:], train, parent[n:], wide, z["cluster4"], result)
        result["export"] = manifest
        report_path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(3):
        run()
