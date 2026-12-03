"""Replay three fixed exports and compare paired predictions on the same bookings."""

import itertools
import json
import os
from pathlib import Path
import sys

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import load_validation
from experiments.causilo_full_control_d03.validation_mix import cohort, REPLICATES
from experiments.causilo_seed_base_d03.run import score
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_four_member, load_representation

REPORT = ROOT / "reports"
NAME = "frozen_queue_comparison_d03"
NAMES = ("representation_59298023", "paired_target_views", "eight_region", "tababax_eight")
EXPORTS = ("causilo_paired_target_views", "eight_region_four_ordinary", "tababax_eight_delta")


def load_oof(ids, y, anchor, rep, known, group, reserved, fold):
    n = len(y)
    ordinary, full, regional, f = load_validation(ids, y, known)
    np.testing.assert_array_equal(f, fold[:n])
    with np.load(ART / "dec02_audit_exact_profile_donors/aligned.npz") as old, \
            np.load(ART / "causilo_cluster_context_d02/aligned.npz") as one:
        np.testing.assert_array_equal(ids, old["ids"])
        np.testing.assert_array_equal(ids[:n], one["ids"])
        parts = (old["parent"][:n], one["conditioned"], one["original"], regional, ordinary)
    np.testing.assert_array_equal(score(full, *parts)[known], anchor[:n][known])
    out = np.full((n, 4), np.nan)
    out[:, 0] = rep[:n]
    for k in range(5):
        q = np.flatnonzero(known & (f == k))
        t = np.flatnonzero((f != k) & ~reserved[:n])
        assert not np.intersect1d(group[t], group[q]).size
        with np.load(ART / "causilo_paired_target_views_d03" / f"{k}.npz") as mirror:
            np.testing.assert_array_equal(t, mirror["train"])
            np.testing.assert_array_equal(ids[q], mirror["ids"])
            new_base = (full[q].astype(float) + mirror["p"].astype(float)) / 2
            out[q, 1] = score(new_base, *(a[q] for a in parts))
        new_regional = np.full(len(q), np.nan)
        for c in range(6):
            basename = f"fold{k}_cluster{c}.npz"
            previous = ART / "causilo_four_member_context_d02" / basename
            with np.load(previous) as old_region, np.load(ART / "causilo_eight_context_members_d03" / basename) as z:
                qq = z["q"]
                np.testing.assert_array_equal(old_region["query"], qq)
                np.testing.assert_array_equal(regional[qq], old_region["p"])
                np.testing.assert_array_equal(z["ids"], ids[qq])
                assert str(z["source_sha256"]) == sha256(previous)
                assert np.isin(old_region["train"], t).all() and np.isin(qq, q).all()
                ix = np.searchsorted(q, qq)
                assert np.isnan(new_regional[ix]).all()
                new_regional[ix] = z["p"]
        out[q, 2] = replay(anchor[q], regional[q], new_regional, .5, 1e-7)
        source = ART / "tabicl_cluster_context_d02" / f"fold{k}_ordinary.npz"
        with np.load(ART / "tababax_probe_d03" / f"fold{k}_tababax_8.npz") as a, np.load(source) as support, \
                np.load(ART / "tabicl_eight_view_d03" / f"fold{k}_ordinary.npz") as c:
            for observed in (a["query"], support["ask"], c["query"]):
                np.testing.assert_array_equal(q, observed)
            np.testing.assert_array_equal(a["query_ids"], ids[q])
            np.testing.assert_array_equal(a["support"], support["support"])
            np.testing.assert_array_equal(a["support_ids"], ids[a["support"]])
            np.testing.assert_array_equal(support["support_labels"], y[a["support"]])
            assert np.isin(a["support"], t).all() and int(c["members"]) == 8
            assert str(c["source_hash"]) == sha256(source)
            out[q, 3] = replay(rep[q], c["p"], a["p"], .5, .001)
    np.testing.assert_array_equal(np.isfinite(out), np.repeat(known[:, None], 4, axis=1))
    return out[known]


def load_test(ids, anchor, rep):
    scores = [rep]
    metadata = {}
    for model, tag in zip(NAMES[1:], EXPORTS):
        name = "proposal_rank_first_" + tag
        directory = ART / name
        archive = directory / "prediction_packet.npz"
        csv = directory / "submission.csv"
        manifest = json.loads((REPORT / name / "manifest.json").read_text())
        assert manifest == json.loads((directory / "manifest.json").read_text())
        assert manifest["sha256"] == sha256(csv) and manifest["model_sha256"] == sha256(archive)
        assert manifest["reload_difference"] == 0 and manifest["rows"] == len(ids)
        with np.load(archive) as z:
            np.testing.assert_array_equal(z["ids"], ids)
            if model == "paired_target_views":
                parts = [z[key] for key in ("vote", "cluster1", "ordinary1", "cluster4", "ordinary4")]
                np.testing.assert_array_equal(score(z["ordinary"], *parts), anchor)
                p = score((z["ordinary"].astype(float) + z["mirrored"]) / 2, *parts)
            elif model == "eight_region":
                np.testing.assert_array_equal(z["parent"], anchor)
                p = replay(anchor, z["old_region"], z["new_region"], float(z["weight"]), float(z["clip"]))
            else:
                np.testing.assert_array_equal(z["parent"], rep)
                p = replay(rep, z["tabicl8"], z["tababax8"], float(z["weight"]), float(z["clip"]))
        labels = pd.read_csv(csv)
        saved = pd.read_csv(directory / "test_probabilities.csv",
                            converters={"probability": float, "reload_probability": float})
        np.testing.assert_array_equal(labels.PassengerId, ids)
        np.testing.assert_array_equal(saved.PassengerId, ids)
        np.testing.assert_array_equal(labels.Transported, p >= .5)
        np.testing.assert_array_equal(saved.probability, p)
        np.testing.assert_array_equal(saved.reload_probability, p)
        scores.append(p)
        metadata[model] = dict(export=name, sha256=manifest["sha256"], packet_sha256=manifest["model_sha256"])
    return np.stack(scores, axis=1), metadata


def compare(y, p, group, cell, test_mass):
    d = p >= .5
    right = (d == y[:, None]).astype(int)
    differences = {f"{NAMES[b]}_vs_{NAMES[a]}": right[:, b] - right[:, a]
                   for a, b in itertools.combinations(range(len(NAMES)), 2)}
    result = cohort(group, cell, differences, test_mass)
    counts = np.bincount(cell, minlength=8)
    weight = (test_mass / counts)[cell]
    loss = -np.log(np.where(y[:, None], p, 1. - p).clip(1e-15, 1.))
    result["models"] = {name: dict(correct=int(right[:, i].sum()), accuracy=float(right[:, i].mean()),
                                   standardized_accuracy=float(weight @ right[:, i]),
                                   log_loss=float(loss[:, i].mean()), standardized_log_loss=float(weight @ loss[:, i]),
                                   predicted_true=int(d[:, i].sum())) for i, name in enumerate(NAMES)}
    return result


def overlaps(p, y=None):
    decisions = p >= .5
    changes = decisions != decisions[:, [0]]
    counts = {NAMES[i]: int(changes[:, i].sum()) for i in range(1, len(NAMES))}
    pairs = {}
    for a, b in itertools.combinations(range(1, len(NAMES)), 2):
        intersection = changes[:, a] & changes[:, b]
        only_a, only_b = changes[:, a] & ~changes[:, b], changes[:, b] & ~changes[:, a]
        pair = dict(both_change_baseline=int(intersection.sum()), first_only=int(only_a.sum()),
                    second_only=int(only_b.sum()), disagree=int((decisions[:, a] != decisions[:, b]).sum()))
        if y is not None:
            for key, mask, i in (("both", intersection, a), ("first_only", only_a, a), ("second_only", only_b, b)):
                pair[key + "_correct"] = int(np.sum(decisions[mask, i] == y[mask]))
                pair[key + "_wrong"] = int(np.sum(decisions[mask, i] != y[mask]))
            q = decisions[:, a] != decisions[:, b]
            pair.update(first_wins=int(np.sum(decisions[q, a] == y[q])),
                        second_wins=int(np.sum(decisions[q, b] == y[q])))
        pairs[f"{NAMES[a]}__{NAMES[b]}"] = pair
    return dict(changed_from_reference=counts, pairs=pairs, all_three=int(changes[:, 1:].all(axis=1).sum()),
                any_candidate=int(changes.any(axis=1).sum()))


def receipt_scan(ids, probabilities, metadata):
    hist = []
    checked = 0
    for path in sorted(REPORT.glob("*/online_attempts/*.json")):
        r = json.loads(path.read_text())
        if r.get("competition") != "spaceship-titanic" or not r.get("submission_ref"):
            continue
        record = dict(reference=r["submission_ref"], digest=r["file_sha256"], score=r["evaluation"]["Public Score"])
        csv = ART / r["run"] / "submission.csv"
        if csv.exists() and sha256(csv) == record["digest"]:
            df = pd.read_csv(csv)
            np.testing.assert_array_equal(df.PassengerId, ids)
            bit = df.Transported.to_numpy(bool)
            record["distance"] = (bit[:, None] != (probabilities >= .5)).sum(axis=0)
            checked += 1
        hist.append(record)
    for i, name in enumerate(NAMES[1:], start=1):
        meta = metadata[name]
        meta["hash_matches"] = [r["reference"] for r in hist if meta["sha256"] == r["digest"]]
        ranked = sorted((int(r["distance"][i]), r["reference"], r["score"]) for r in hist if "distance" in r)
        meta["label_matches"] = [ref for dist, ref, _ in ranked if dist == 0]
        meta["closest_scored"] = [dict(changes=d, reference=ref, public_score=s) for d, ref, s in ranked[:3]]
    return dict(receipts=len(hist), unique_receipt_hashes=len({r["digest"] for r in hist}),
                verified_historical_csvs=checked, candidates=metadata)


def main():
    ids, y, rep, known, later = load_representation()
    rid, truth, anchor, common, late = load_four_member()
    for a, b in ((rid, ids), (truth, y), (common, known), (late, later)):
        np.testing.assert_array_equal(a, b)
    n = len(y)
    assert known.sum() == 8532 and later.sum() == 1033 and len(ids) - n == 4277
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as design:
        np.testing.assert_array_equal(design["ids"], ids)
        np.testing.assert_array_equal(design["y"], y)
        group, cell, reserved, fold = (design[k] for k in ("group", "cells", "reserved", "folds"))
        fold = fold[0]
    oof = load_oof(ids, y, anchor, rep, known, group, reserved, fold)
    test, metadata = load_test(ids[n:], anchor[n:], rep[n:])
    q = np.flatnonzero(known)
    test_counts = np.bincount(cell[n:], minlength=8)
    existing = json.loads((REPORT / "rank_first/validation_mix.json").read_text())
    np.testing.assert_array_equal(test_counts, existing["test_cell_counts"])
    assert not np.intersect1d(group[q], group[n:]).size
    scopes = {"all_oof": np.ones(len(q), bool), "earlier": ~later[q], "later": later[q]}
    info = dict(reference="59298023", models=NAMES, test_rows=len(test), test_cell_counts=test_counts.tolist(),
                cell_definition=existing["cell_definition"], threshold=.5, bootstrap_replicates=REPLICATES,
                bootstrap_seed=81203, estimand=existing["estimand"], cohorts={}, folds={},
                overlap_oof=overlaps(oof, y[q]), overlap_test=overlaps(test),
                official_history=receipt_scan(ids[n:], test, metadata))
    for label, mask in scopes.items():
        info["cohorts"][label] = compare(y[q][mask], oof[mask], group[q][mask], cell[q][mask], test_counts / len(test))
    for k in range(5):
        mask = fold[q] == k
        good = ((oof[mask] >= .5) == y[q][mask, None]).sum(axis=0)
        info["folds"][k] = dict(rows=int(mask.sum()), correct={name: int(c) for name, c in zip(NAMES, good)})
    assert "torch" not in sys.modules
    output = ART / NAME / "aligned.npz"
    np.savez_compressed(output, names=np.array(NAMES), oof_ids=ids[q], oof_y=y[q], oof_group=group[q],
                        oof_fold=fold[q], oof_cell=cell[q], oof_probability=oof, test_ids=ids[n:],
                        test_probability=test, test_group=group[n:], test_cell=cell[n:])
    with np.load(output) as z:
        for key, v in (("oof_y", y[q]), ("oof_probability", oof), ("test_probability", test)):
            np.testing.assert_array_equal(z[key], v)
    info["probability_packet_sha256"] = sha256(output)
    (REPORT / NAME / "results.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info["cohorts"]["all_oof"]["paired"]), flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
