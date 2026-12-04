"""Measure an independent eight-member regional seed against both scored region sizes."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import load_crossed_region, load_eight_region, load_four_member, representation_contexts

TAG = "causilo_region_second_seed_d04"
ART = ROOT / "artifacts"
OUT = ART / TAG
REPORT = ROOT / "reports" / TAG
VERSION = "rank_first_two_seed_eight_region"
ORIGINAL = ART / "causilo_four_member_context_d02"
EIGHT = ART / "causilo_eight_context_members_d03"
WEIGHT = .5
CLIP = 1e-7
FIELDS = ("parent4", "champion", "regional4", "seed441", "seed17771", "mean", "seed_only", "candidate")


def compare(y, scores):
    pairs = {
        "candidate_vs_59325896": ("champion", "candidate"),
        "candidate_vs_59260190": ("parent4", "candidate"),
        "second_seed_only_vs_champion": ("champion", "seed_only"),
        "native_mean_vs_441": ("seed441", "mean"),
        "native_mean_vs_four": ("regional4", "mean"),
        "native_second_vs_441": ("seed441", "seed17771"),
    }
    return {name: comparison(y, scores[old], scores[new]) for name, (old, new) in pairs.items()}


def forecast(tag, q, ids, parent4, champion):
    four, first, second = (np.full(len(q), np.nan) for _ in range(3))
    peak = 0
    for c in range(6):
        name = f"{tag}_cluster{c}.npz"
        src, ref, new = ORIGINAL / name, EIGHT / name, OUT / name
        if not new.exists():
            subprocess.run([str(ROOT / ".venv-mitra/bin/python"), "-Bu", str(Path(__file__).with_name("worker.py")),
                            tag, str(c)], check=True)
        with np.load(src) as z4, np.load(ref) as z8, np.load(new) as other:
            rows = z4["query"]
            for a, b in ((rows, z8["q"]), (rows, other["query"]), (ids[rows], other["ids"]),
                         (z4["train"], other["support"])):
                np.testing.assert_array_equal(a, b)
            assert other["support_sha"].item() == sha256(src) and other["reference_sha"].item() == sha256(ref)
            assert int(other["seed"]) == 17771 and int(other["members"]) == 8
            loc = np.searchsorted(q, rows)
            np.testing.assert_array_equal(rows, q[loc])
            assert np.isnan(first[loc]).all()
            four[loc], first[loc], second[loc] = z4["p"], z8["p"], other["p"]
            peak = max(peak, int(other["rss_mib"]))
    assert np.isfinite(np.stack([four, first, second])).all()
    np.testing.assert_array_equal(replay(parent4[q], four, first, WEIGHT, CLIP), champion[q])
    mean = (first + second) / 2
    seed_only = replay(parent4[q], four, second, WEIGHT, CLIP)
    candidate = replay(parent4[q], four, mean, WEIGHT, CLIP)
    np.testing.assert_allclose(replay(champion[q], first, mean, WEIGHT, CLIP), candidate, rtol=0, atol=8e-12)
    return dict(zip(FIELDS, (parent4[q], champion[q], four, first, second, mean, seed_only, candidate))), peak


def freeze(ids, scores, report):
    name = "proposal_" + VERSION
    dest, signed = ART / name, ROOT / "reports" / name
    for d in (dest, signed):
        d.mkdir(exist_ok=True)
    packet = dest / "prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet, ids=ids, **{k: scores[k] for k in ("parent4", "regional4", "seed441", "seed17771")})
    with np.load(packet) as z:
        np.testing.assert_array_equal(ids, z["ids"])
        average = (z["seed441"] + z["seed17771"]) / 2
        restored = replay(z["parent4"], z["regional4"], average, WEIGHT, CLIP)
    np.testing.assert_array_equal(scores["candidate"], restored)
    path = dest / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids, Transported=restored>=.5)).to_csv(path, index=False)
    probability = dest / "test_probabilities.csv"
    pd.DataFrame(dict(PassengerId=ids, probability=scores["candidate"], reload_probability=restored)).to_csv(probability, index=False)
    check = pd.read_csv(probability, float_precision="round_trip")
    np.testing.assert_array_equal(check.probability, restored)
    np.testing.assert_array_equal(check.reload_probability, restored)
    manifest = dict(**validate_submission(path, ROOT / "data/official/test.csv"), version=VERSION,
                    parent_submission_ref="59325896", model_sha256=sha256(packet), reload_difference=0,
                    changed=int(((restored >= .5) != (scores["champion"] >= .5)).sum()), training_rows=8693)
    receipts = [json.loads(p.read_text()) for p in (ROOT / "reports").glob("*/online_attempts/*.json")]
    report["duplicate_refs"] = [r.get("submission_ref") for r in receipts if r.get("file_sha256") == manifest["sha256"]]
    for d in (dest, signed):
        for filename, metadata in (("manifest", manifest), ("selection", dict(report,version=VERSION))):
            (d / f"{filename}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return manifest


def main():
    ids, y, champion, known, late = load_eight_region()
    ids4, y4, parent4, known4, late4 = load_four_member()
    for a, b in zip((ids, y, known, late), (ids4, y4, known4, late4)):
        np.testing.assert_array_equal(a, b)
    weights = ART / "causilo_d02/model.safetensors"
    expected = next(row["lfs"]["oid"] for row in json.loads((weights.parent / "pin.json").read_text())
                    if row["path"] == "classifier/model.safetensors")
    assert sha256(weights) == expected
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as layout:
        np.testing.assert_array_equal(layout["ids"], ids)
        folds = layout["folds"][0, :len(y)]
    all_scores = {f: np.full(len(y), np.nan) for f in FIELDS}
    rid, truth, crossed, mask, later = load_crossed_region()
    for a, b in zip((ids, y, known, late), (rid, truth, mask, later)):
        np.testing.assert_array_equal(a, b)
    contexts = list(representation_contexts(ids, len(y), known))
    with np.load(ART / "proposal_rank_first_eight_region_plus_tabicl_representation/prediction_packet.npz") as z:
        cross_weight, cross_clip = float(z["weight"]), float(z["clip"])
    transferred = np.full(len(y), np.nan)
    report = dict(reference="59325896", previous_reference="59260190", seeds=[441, 17771], members_per_seed=8,
                  model_sha256=expected, weight=WEIGHT, clip=CLIP, support=2048, folds={}, peak_rss_mib=0,
                  formula="Average the two seed probabilities before replacing the regional term. All other components match the scored model.",
                  gate="Evaluate folds 4 and 0 first. Stop when net vs champion is negative with no positive fold, or nonpositive with non-improving native mean log loss. After five folds require net gains against both scored forecasts, and a nonnegative later fold or at least three positive folds.")
    for k in (4, 0, 1, 2, 3):
        q = np.flatnonzero(known & (folds == k))
        scores, peak = forecast(f"fold{k}", q, ids, parent4, champion)
        np.savez_compressed(OUT / f"fold{k}_aggregate.npz", ids=ids[q], query=q, **scores)
        report["peak_rss_mib"] = max(report["peak_rss_mib"], peak)
        for key in FIELDS:
            all_scores[key][q] = scores[key]
        observed = np.isfinite(all_scores["candidate"])
        report["folds"][str(k)] = compare(y[q],scores)
        report["pooled"] = compare(y[observed], {key: a[observed] for key, a in all_scores.items()})
        cx_q, ordinary, expert = contexts[k]
        np.testing.assert_array_equal(q, cx_q)
        np.testing.assert_array_equal(replay(champion[q], ordinary, expert, cross_weight, cross_clip), crossed[q])
        transferred[q] = replay(scores["candidate"], ordinary, expert, cross_weight, cross_clip)
        report["folds"][str(k)]["transfer_vs_59326492"] = comparison(y[q], crossed[q], transferred[q])
        report["pooled"]["transfer_vs_59326492"] = comparison(y[observed], crossed[:len(y)][observed], transferred[observed])
        net = report["pooled"]["candidate_vs_59325896"]["net"]
        native = report["pooled"]["native_mean_vs_441"]
        positive = sum(v["candidate_vs_59325896"]["net"]>0 for v in report["folds"].values())
        report["status"] = "running"
        if k == 0 and ((net < 0 and positive == 0) or
                       (net <= 0 and native["after_log_loss"] >= native["before_log_loss"])):
            report["status"] = "retired_after_pilot"
        if k == 3:
            np.testing.assert_array_equal(known,observed)
            eligible = (net > 0 and report["pooled"]["candidate_vs_59260190"]["net"] > 0 and
                        (report["folds"]["4"]["candidate_vs_59325896"]["net"] >= 0 or positive >= 3))
            report["status"] = "eligible" if eligible else "retired"
        (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(k, net, round(native["after_log_loss"]-native["before_log_loss"],6), report["status"], flush=True)
        if report["status"].startswith("retired"):
            return
    q = np.arange(len(y),len(ids))
    scores, peak = forecast("full",q,ids,parent4,champion)
    report["peak_rss_mib"] = max(report["peak_rss_mib"], peak)
    report["status"] = "frozen"
    result = freeze(ids[q],scores,report)
    (REPORT / "results.json").write_text(json.dumps(report,indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
