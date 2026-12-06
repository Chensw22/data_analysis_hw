"""Compare nodewise Hellinger discriminant projections to two matched native forests."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import resource
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/ydf_hellinger_forest_d06"
REPORT = ROOT / "reports" / OUT.name
sys.path[:0] = [str(OUT / "packages"), str(ROOT)]

import numpy as np
import pandas as pd
import ydf
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import load_members, MEMBERS
from experiments.frozen_export_inventory_d06.audit import inventory, decisions
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows, FEES
from kaggle_workflow import sha256, validate_submission

PROTOCOL = REPORT / "protocol.json"
CATEGORICAL = ("HomePlanet", "Destination", "CryoSleep", "VIP", "Deck", "Side")
ARMS = ("MHLD_OBLIQUE", "AXIS_ALIGNED", "SPARSE_OBLIQUE")
SOURCE = REPORT / "source.json"


def peer_mean(value, groups):
    grouped = value.groupby(groups)
    count = grouped.transform("count") - value.notna().astype(int)
    return (grouped.transform("sum") - value.fillna(0)) / count.where(count > 0)


def features(frame, groups, train):
    numeric = {}
    for name in ("Age", "CabinNumber", "BookingSize", *FEES, "TotalPaid"):
        value = frame[name].astype(float)
        numeric[name] = np.log1p(value) if name in (*FEES, "TotalPaid") else value
        numeric[f"{name}_observed"] = value.notna().astype(float)
    for name in FEES:
        numeric[f"{name}_paid"] = (frame[name] > 0).astype(float)
        numeric[f"{name}_share"] = frame[name] / frame["TotalPaid"].where(frame["TotalPaid"] > 0)
        numeric[f"{name}_peers"] = peer_mean(numeric[name], groups)
    sleep = frame["CryoSleep"].map({"True": 1., "False": 0.}).astype(float)
    assert sleep.notna().sum() == frame["CryoSleep"].notna().sum()
    numeric["peers_asleep"] = peer_mean(sleep, groups)
    for name in CATEGORICAL:
        levels = frame[name].fillna("?").to_numpy(dtype=str)
        for number, level in enumerate(np.unique(levels[train])):
            numeric[f"{name}_{number}"] = (levels == level).astype(float)
    frame = pd.DataFrame(numeric)
    training = frame.iloc[train]
    filled = frame.fillna(training.median())
    means, scales = filled.iloc[train].mean(), filled.iloc[train].std(ddof=0)
    names = scales.index[scales > 1e-7].tolist()
    result = ((filled[names] - means[names]) / scales[names]).to_numpy(dtype=np.float32)
    assert np.isfinite(result).all()
    return names, result


def model_for(arm):
    extra = {}
    if arm == "MHLD_OBLIQUE":
        extra = dict(mhld_oblique_max_num_attributes=3, mhld_oblique_sample_attributes=True)
    elif arm == "SPARSE_OBLIQUE":
        extra = dict(sparse_oblique_max_num_features=3, sparse_oblique_projection_density_factor=3.,
                     sparse_oblique_max_num_projections=10, sparse_oblique_num_projections_exponent=1.,
                     sparse_oblique_weights="BINARY")
    return ydf.RandomForestLearner(
        label="outcome", num_threads=1, random_seed=72553, num_trees=256, max_depth=14, min_examples=8,
        winner_take_all=False, compute_oob_performances=False, sampling_with_replacement=True,
        num_candidate_attributes=10, split_axis=arm, **extra
    )


def packet(tag, frame, y, groups, ids):
    t, q = get_rows(tag)
    assert np.unique(t).size == len(t) and np.unique(q).size == len(q)
    assert not np.intersect1d(groups[t], groups[q]).size and t.max() < len(y)
    path = OUT / f"{tag}.npz"
    if not path.exists():
        names, x = features(frame, groups, t)
        training = {name: x[t, k] for k, name in enumerate(names)}
        query = {name: x[q, k] for k, name in enumerate(names)}
        training["outcome"] = y[t].astype(str)
        result, metadata = [], {}
        for arm in ARMS:
            start = time.monotonic()
            model = model_for(arm).train(training)
            assert model.label_classes() == ["0", "1"] and model.num_trees() == 256
            prob = model.predict(query, num_threads=1)
            with tempfile.TemporaryDirectory() as tmp:
                model.save(tmp)
                loaded = ydf.load_model(tmp)
                reversed_query = {name: col[::-1].copy() for name, col in query.items()}
                np.testing.assert_array_equal(loaded.predict(reversed_query, num_threads=1)[::-1], prob)
            widths = Counter()
            for tree in range(model.num_trees()):
                condition = model.get_tree(tree).root.condition
                weights = getattr(condition, "weights", [1.])
                widths[int(np.count_nonzero(weights))] += 1
            if arm == "AXIS_ALIGNED":
                assert widths == {1: 256}
            else:
                assert sum(n for w, n in widths.items() if w > 1) > 0 and max(widths) <= 3
            result.append(prob)
            metadata[arm] = {"root_active_terms": dict(widths), "seconds": round(time.monotonic() - start, 2)}
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, t=t, q=q, ids=ids[q], train_ids=ids[t], labels=y[t], arm=ARMS, p=result,
                            features=names, metadata=json.dumps(metadata), protocol=sha256(PROTOCOL), source=sha256(SOURCE))
        tmp.replace(path)
    with np.load(path) as z:
        for name, expected in [("t", t), ("q", q), ("ids", ids[q]), ("train_ids", ids[t]), ("labels", y[t]),
                               ("arm", ARMS), ("protocol", sha256(PROTOCOL)), ("source", sha256(SOURCE))]:
            np.testing.assert_array_equal(z[name], expected)
        p = z["p"].astype(float)
        assert p.shape == (3, len(q)) and np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
        return q, p, json.loads(str(z["metadata"].item())), sha256(path)


def score(y, base, prediction):
    correct = (prediction >= .5) == y
    before = (base >= .5) == y
    return {"rows": len(y), "correct": int(correct.sum()), "base_correct": int(before.sum()),
            "repairs": int((correct & ~before).sum()), "harms": int((~correct & before).sum()),
            "net": int(correct.sum() - before.sum()),
            "log_loss": float(log_loss(y, prediction.clip(1e-7, 1.-1e-7), labels=[0, 1])),
            "base_log_loss": float(log_loss(y, base.clip(1e-7, 1.-1e-7), labels=[0, 1]))}


def metrics(y, base, p):
    return {arm: {"native": score(y, base, row), "blend": score(y, base, .7*base + .3*row)}
            for arm, row in zip(ARMS, p, strict=True)}


def evaluate(prefix, frame, y, groups, ids, members, known, late):
    p = np.full((3, len(y)), np.nan)
    ref = np.full(len(y), np.nan)
    base = members.mean(0)
    report = {"folds": {}, "files": {}, "tree_checks": {}}
    for k in (4, 0, 1, 2, 3):
        tag = f"{prefix}{k}"
        q, raw, tree_info, digest = packet(tag, frame, y, groups, ids)
        assert not np.isfinite(p[:, q]).any()
        r = references(tag, ids, y, base)
        ref[q] = r["four_model"] if prefix == "alt" else r["scored"]
        p[:, q] = raw
        report["folds"][tag] = metrics(y[q], ref[q], raw)
        report["files"][tag] = digest
        report["tree_checks"][tag] = tree_info
        print(tag, [report["folds"][tag][arm]["blend"]["net"] for arm in ARMS], flush=True)
    cohort = np.isfinite(ref)
    np.testing.assert_array_equal(cohort, known if prefix == "fold" else np.ones(len(y), dtype=bool))
    masks = {"overall": cohort, "late": late, "historical_cohort": known}
    if prefix == "fold":
        votes = members[:, :len(y)] >= .5
        masks["all_four_agree"] = known & np.all(votes == votes[0], axis=0)
    for key, mask in masks.items():
        report[key] = metrics(y[mask], ref[mask], p[:, mask])
    return report


def main():
    frame, y, groups, ids = load_manifest()
    ids2, y2, members, known, late = load_members()
    np.testing.assert_array_equal(ids, ids2)
    np.testing.assert_array_equal(y, y2)
    assert ydf.__version__ == "0.17.0"
    report = {"protocol": sha256(PROTOCOL), "source": sha256(SOURCE), "parents": MEMBERS}
    for name, prefix in (("historical", "fold"), ("alternate", "alt")):
        report[name] = evaluate(prefix, frame, y, groups, ids, members, known, late)
    historical, alternate = report["historical"], report["alternate"]
    hist = [historical["overall"][a]["blend"]["net"] for a in ARMS]
    alt = [alternate["overall"][a]["blend"]["net"] for a in ARMS]
    late_net = historical["late"][ARMS[0]]["blend"]["net"]
    positive_folds = sum(v[ARMS[0]]["blend"]["net"] > 0 for v in historical["folds"].values())
    eligible = hist[0] > max(0, *hist[1:]) and alt[0] > 0 and positive_folds >= 2 and late_net >= 0
    report.update(eligible=bool(eligible), historical_pos_folds=positive_folds,
                  alt_exceeds_both_controls=bool(alt[0] > max(alt[1:])), peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print("historical", hist, "alternate", alt, "late", late_net, "eligible", eligible, flush=True)
    if eligible:
        q, raw, _, digest = packet("full", frame, y, groups, ids)
        official = pd.read_csv(ROOT / "data/official/test.csv")
        np.testing.assert_array_equal(official.PassengerId, ids[q])
        pred = .7*members.mean(0)[q] + .3*raw[0]
        baseline = members.mean(0)[q] >= .5
        hard = pred >= .5
        changes = int((hard != baseline).sum())
        _, official_vectors = inventory(ids[q], datetime.now(timezone.utc))
        key = hashlib.sha256(hard.astype(np.uint8).tobytes()).hexdigest()
        same = official_vectors.get(key, [])
        same_local = [str(p.parent.name) for p in (ROOT / "artifacts").glob("proposal_*/submission.csv")
                      if np.array_equal(hard, decisions(p, ids[q]))]
        info = {"full_model_sha256": digest, "changes": changes, "same_receipts": same, "same_local": same_local}
        if changes and not same and not same_local:
            csv = OUT / "submission.csv"
            pd.DataFrame({"PassengerId": ids[q], "Transported": hard}).to_csv(csv, index=False)
            validate_submission(csv, ROOT / "data/official/test.csv")
            np.testing.assert_array_equal(decisions(csv, ids[q]), hard)
            info["sha256"] = sha256(csv)
        (REPORT / "full.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    ydf.verbose(0)
    with threadpool_limits(1):
        main()
