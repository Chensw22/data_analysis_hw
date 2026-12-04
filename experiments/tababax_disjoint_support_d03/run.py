"""Cover every eligible support row exactly once, averaging two matched native architectures."""

import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import load_representation

ART = ROOT / "artifacts"
NAME = "tababax_disjoint_support_d03"
OUT = ART / NAME
REPORT = ROOT / "reports" / NAME
FROZEN = ART / "tababax_probe_d03"
DESIGN = ART / "dec02_three_action_repair_policy/design.npz"
MODELS = ("tabicl", "tababax")
WEIGHTS = dict(tabicl=ART / "pretrained/tabicl-classifier-v2-20260212.ckpt", tababax=FROZEN / "classifier.ckpt")
HASHES = dict(tabicl="bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0",
              tababax="7ee6b248f9b174da79aed226a3542480600d4cdd489732765466a1a36556bd3e")
PROPOSAL = "proposal_rank_first_tababax_disjoint_support"


def partition(tag):
    with np.load(DESIGN) as z:
        ids, y, groups = z["ids"], z["y"], z["group"]
        f, reserved = z["folds"][0], z["reserved"]
    n = len(y)
    source = ART / "tabicl_cluster_context_d02" / f"{tag}_ordinary.npz"
    with np.load(source) as z:
        anchor, q = z["support"], z["ask"]
        np.testing.assert_array_equal(z["query_ids"], ids[q])
        np.testing.assert_array_equal(z["support_ids"], ids[anchor])
        np.testing.assert_array_equal(z["support_labels"], y[anchor])
    if tag == "full":
        pool = np.arange(n)
        np.testing.assert_array_equal(q, np.arange(n, len(ids)))
    else:
        k = int(tag[-1])
        pool = np.flatnonzero((f[:n] != k) & ~reserved[:n])
        assert np.all(f[q] == k) and q.max() < n
    assert len(anchor) == len(np.unique(anchor)) == 2048 and np.isin(anchor, pool).all()
    assert not np.intersect1d(groups[pool], groups[q]).size
    rest = np.setdiff1d(pool, anchor)
    leftover_bookings = np.unique(groups[rest])
    block_count = max(1, (len(rest) + 1024) // 2048)
    buckets = [[] for _ in range(block_count)]
    sizes = np.zeros(block_count, dtype=int)
    for booking in np.random.default_rng(441).permutation(leftover_bookings):
        members = rest[groups[rest] == booking]
        b = int(sizes.argmin())
        buckets[b].extend(members)
        sizes[b] += len(members)
    blocks = [anchor] + [np.sort(np.array(rows, dtype=int)) for rows in buckets]
    np.testing.assert_array_equal(np.sort(np.concatenate(blocks)), pool)
    assert not any(np.intersect1d(groups[a], groups[b]).size for i, a in enumerate(blocks[1:], 1)
                   for b in blocks[i+1:])
    return ids, y, groups, pool, q, blocks


def local_path(tag, block, model):
    return OUT / f"{tag}_block{block}_{model}.npz"


def cached(tag, block, model, ids, y, rows, q):
    path = local_path(tag, block, model)
    if block == 0:
        src = ART / "tabicl_cluster_context_d02" / f"{tag}_ordinary.npz"
        if model == "tabicl":
            with np.load(ART / "tabicl_eight_view_d03" / f"{tag}_ordinary.npz") as z:
                assert str(z["source_hash"]) == sha256(src) and int(z["members"]) == 8 and str(z["device"]) == "cpu"
                np.testing.assert_array_equal(z["query"], q)
                p = z["p"]
        else:
            with np.load(FROZEN / f"{tag}_tababax_8.npz") as z:
                np.testing.assert_array_equal(z["support"], rows)
                np.testing.assert_array_equal(z["support_ids"], ids[rows])
                np.testing.assert_array_equal(z["query"], q)
                np.testing.assert_array_equal(z["query_ids"], ids[q])
                p = z["p"]
    else:
        with np.load(path) as z:
            for key, a in (("query", q), ("support", rows), ("query_ids", ids[q]), ("support_ids", ids[rows]),
                           ("labels", y[rows])):
                np.testing.assert_array_equal(z[key], a)
            assert str(z["checkpoint_sha256"]) == HASHES[model]
            assert int(z["members"]) == 8 and int(z["seed"]) == 441
            p = z["p"]
    assert p.shape == (len(q),) and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
    return p.astype(float)


def fit(tag, block, model):
    import torch
    from experiments.tababax_probe_d03.run import read_rows
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ids, y, _, _, q, blocks = partition(tag)
    rows = blocks[block]
    path = local_path(tag, block, model)
    if block == 0 or path.exists():
        cached(tag, block, model, ids, y, rows, q)
        return
    x, truth, roster, original, ask = read_rows("full" if tag == "full" else int(tag[-1]))
    for a, b in ((ids, roster), (y, truth), (q, ask), (blocks[0], original)):
        np.testing.assert_array_equal(a, b)
    assert x.shape == (len(ids), 15) and sha256(WEIGHTS[model]) == HASHES[model]
    cfg = dict(n_estimators=8, device="cpu", n_jobs=1, batch_size=1, random_state=441,
               use_amp=False, use_fa3=False, allow_auto_download=False, model_path=WEIGHTS[model])
    if model == "tababax":
        from tababax import TabAbaxClassifier
        classifier = TabAbaxClassifier(context_subsample=False, **cfg)
    else:
        from tabicl import TabICLClassifier
        classifier = TabICLClassifier(checkpoint_version=WEIGHTS[model].name, kv_cache=False, **cfg)
    start = time.monotonic()
    classifier.fit(x.iloc[rows], y[rows])
    np.testing.assert_array_equal(classifier.classes_, [0, 1])
    assert classifier.n_samples_in_ == len(rows)
    prob = classifier.predict_proba(x.iloc[q])
    np.testing.assert_allclose(prob.sum(1), 1., atol=3e-6)
    elapsed = round(time.monotonic() - start, 2)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, query=q, support=rows, support_ids=ids[rows], query_ids=ids[q], labels=y[rows],
                        p=prob[:, 1].astype(float), members=8, seed=441, checkpoint_sha256=HASHES[model],
                        seconds=elapsed, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    tmp.replace(path)
    cached(tag, block, model, ids, y, rows, q)
    print(tag, block, model, len(rows), len(q), elapsed, flush=True)


def forecast(tag, reference, one):
    ids, y, groups, pool, q, blocks = partition(tag)
    originals, averages = [], []
    sizes = [len(rows) for rows in blocks]
    for model in MODELS:
        scores = []
        for b, support in enumerate(blocks):
            if b and not local_path(tag, b, model).exists():
                subprocess.run([str(ROOT / ".venv-tabpfn/bin/python"), "-B", str(Path(__file__).resolve()),
                                "worker", "--tag", tag, "--block", str(b), "--model", model], check=True)
            scores.append(cached(tag, b, model, ids, y, support, q))
        originals.append(scores[0])
        averages.append(np.average(np.stack(scores), axis=0, weights=sizes))
    single = replay(reference[q], *originals, .5, .001)
    np.testing.assert_array_equal(single, one[q])
    candidate = replay(reference[q], *averages, .5, .001)
    np.savez_compressed(OUT / f"{tag}_aggregate.npz", query=q, query_ids=ids[q], sizes=sizes, pool=pool,
                        **{f"block{i}": support for i, support in enumerate(blocks)},
                        tabicl=averages[0], tababax=averages[1], tabicl_first=originals[0],
                        tababax_first=originals[1], single=single, reference=reference[q], updated=candidate)
    description = dict(pool=len(pool), block_sizes=sizes, queries=len(q), query_group_overlap=0,
                       anchor_bookings_with_leftovers=int(np.intersect1d(groups[blocks[0]],
                           groups[np.concatenate(blocks[1:])]).size))
    return q, np.stack([reference[q], single, candidate, *originals, *averages], axis=1), description


def pair(y, before, after):
    prior, current = (before >= .5) == y, (after >= .5) == y
    return dict(rows=len(y), correct_before=int(prior.sum()), correct_after=int(current.sum()),
                repaired=int((~prior & current).sum()), harmed=int((prior & ~current).sum()),
                net=int(current.sum() - prior.sum()), log_loss_before=log_loss(y, before),
                log_loss_after=log_loss(y, after))


def assess(y, p):
    return {name: pair(y, p[:, a], p[:, b]) for name, a, b in [
        ("vs_59298023", 0, 2), ("vs_frozen_single_support", 1, 2), ("covered_native_architectures", 5, 6),
        ("tabicl_coverage", 3, 5), ("tababax_coverage", 4, 6)]}


def run():
    ids, y, reference, known, later = load_representation()
    n = len(y)
    with np.load(ART / "frozen_queue_comparison_d03/aligned.npz") as z:
        np.testing.assert_array_equal(z["oof_ids"], ids[:n][known])
        np.testing.assert_array_equal(z["test_ids"], ids[n:])
        col, = np.flatnonzero(z["names"] == "tababax_eight")
        one = np.full(len(ids), np.nan)
        one[np.flatnonzero(known)] = z["oof_probability"][:, col]
        one[n:] = z["test_probability"][:, col]
    report = dict(ingredients=dict(seed=441, members=8, target_support=2048, weight=.5, clip=.001),
                  decision="Stop if both initial folds lose to the frozen single support. Export only if all-five "
                           "net correct is positive against both the frozen single support and 59298023.",
                  status="running", folds={})
    all_rows, all_scores = [], []
    path = REPORT / "results.json"
    for k in (4, 0, 1, 2, 3):
        tag = f"fold{k}"
        q, scores, support_info = forecast(tag, reference, one)
        assert known[q].all() and np.all(later[q] == (k == 4))
        all_rows.extend(q)
        all_scores.extend(scores)
        assert len(np.unique(all_rows)) == len(all_rows)
        result = assess(y[q], scores)
        report["folds"][tag] = dict(partition=support_info, metrics=result)
        report["evaluated"] = assess(y[all_rows], np.array(all_scores))
        if k == 0 and all(report["folds"][f"fold{fold}"]["metrics"]["vs_frozen_single_support"]["net"] < 0
                          for fold in (0, 4)):
            report["status"] = "stopped_after_two_losses"
        elif k == 3:
            np.testing.assert_array_equal(np.sort(all_rows), np.flatnonzero(known))
            report["status"] = ("eligible" if all(report["evaluated"][m]["net"] > 0 for m in
                                ("vs_59298023", "vs_frozen_single_support")) else "stopped_at_five_fold_gate")
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(tag, {name: v["net"] for name, v in result.items()}, report["status"], flush=True)
        if report["status"].startswith("stopped"):
            return
    if report["status"] == "eligible":
        q, scores, support_info = forecast("full", reference, one)
        report["full"] = support_info
        report["test"] = dict(changed_vs_reference=int(((scores[:, 0] >= .5) != (scores[:, 2] >= .5)).sum()),
                              changed_vs_single=int(((scores[:, 1] >= .5) != (scores[:, 2] >= .5)).sum()))
        freeze(ids[q], scores, report)
        report["status"] = "exported"
        path.write_text(json.dumps(report, indent=2) + "\n")


def freeze(ids, scores, report):
    dest, docs = ART / PROPOSAL, ROOT / "reports" / PROPOSAL
    for folder in (dest, docs):
        folder.mkdir(exist_ok=True)
    packet = dest / "prediction_packet.npz"
    if not packet.is_file():
        np.savez_compressed(packet, ids=ids, parent=scores[:, 0], tabicl=scores[:, 5], tababax=scores[:, 6],
                            weight=.5, clip=.001)
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"], ids)
        predicted = replay(z["parent"], z["tabicl"], z["tababax"], float(z["weight"]), float(z["clip"]))
    np.testing.assert_array_equal(predicted, scores[:, 2])
    csv = dest / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids, Transported=predicted >= .5)).to_csv(csv, index=False)
    prob = dest / "test_probabilities.csv"
    pd.DataFrame(dict(PassengerId=ids, probability=predicted, reload_probability=scores[:, 2])).to_csv(prob, index=False)
    saved = pd.read_csv(prob, converters={"probability": float, "reload_probability": float})
    np.testing.assert_array_equal(saved.probability, predicted)
    np.testing.assert_array_equal(saved.reload_probability, predicted)
    checked = validate_submission(csv, ROOT / "data/official/test.csv")
    version = PROPOSAL.removeprefix("proposal_")
    manifest = dict(**checked, version=version, training_rows=8693, parent_submission_ref="59298023",
                    changed=report["test"]["changed_vs_reference"], model_sha256=sha256(packet), reload_difference=0)
    receipts = [json.loads(path.read_text()) for path in (ROOT / "reports").glob("*/online_attempts/*.json")]
    selection = dict(version=version, evidence=report, prior_receipt_matches=[
        r.get("submission_ref") for r in receipts if r.get("file_sha256") == checked["sha256"]])
    for folder in (dest, docs):
        for name, data in (("manifest.json", manifest), ("selection.json", selection)):
            (folder / name).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["run", "worker"])
    p.add_argument("--tag", choices=["full"] + [f"fold{k}" for k in range(5)])
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--block", type=int)
    options = p.parse_args()
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        if options.stage == "worker":
            fit(options.tag, options.block, options.model)
        else:
            run()
