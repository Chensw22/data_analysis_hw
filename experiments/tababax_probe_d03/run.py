"""Evaluate two official classifiers on identical, archived booking-disjoint contexts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

for env_name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
    os.environ[env_name] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts/tababax_probe_d03"
REPORT = ROOT / "reports/tababax_probe_d03"
CONTROL = ROOT / "artifacts/tabicl_cluster_context_d02"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ART / "source/src"))
from experiments.lightpfn_d02.run import load_manifest


def read_rows(k):
    x, y, bookings, ids = load_manifest()
    assert x.shape == (len(ids), 15)
    for name in x.select_dtypes(include=["object", "string"]).columns:
        x[name] = x[name].astype(object).where(x[name].notna(), np.nan)
    tag = "full" if k == "full" else f"fold{k}"
    with np.load(CONTROL / f"{tag}_ordinary.npz") as z:
        support, query = z["support"], z["ask"]
        np.testing.assert_array_equal(ids[support], z["support_ids"])
        np.testing.assert_array_equal(ids[query], z["query_ids"])
        np.testing.assert_array_equal(y[support], z["support_labels"])
    with np.load(ROOT / "artifacts/dec02_three_action_repair_policy/design.npz") as design:
        np.testing.assert_array_equal(ids, design["ids"])
        np.testing.assert_array_equal(bookings, design["group"])
        if k == "full":
            np.testing.assert_array_equal(query, np.arange(len(y), len(ids)))
            assert support.max() < len(y)
        else:
            f = design["folds"][0]
            assert np.all(f[support] != k) and np.all(f[query] == k)
            assert not design["reserved"][support].any() and query.max() < len(y)
    assert len(support) == len(np.unique(support)) == 2048
    assert len(query) == len(np.unique(query))
    assert not np.intersect1d(bookings[support], bookings[query]).size
    return x, y, ids, support, query


def infer(name, k, smoke, members):
    x, y, ids, support, query = read_rows(k)
    if smoke:
        support = support[np.linspace(0, len(support) - 1, 64, dtype=int)]
        query = query[np.linspace(0, len(query) - 1, 32, dtype=int)]
    common = dict(n_estimators=members, device="cpu", n_jobs=1, batch_size=1, random_state=441,
                  use_amp=False, use_fa3=False, allow_auto_download=False)
    if name == "tababax":
        from tababax import TabAbaxClassifier
        weight = ART / "classifier.ckpt"
        sha = json.loads((REPORT / "release.json").read_text())["classification"]["sha256"]
        model = TabAbaxClassifier(model_path=weight, context_subsample=False, **common)
    else:
        from tabicl import TabICLClassifier
        weight = ROOT / "artifacts/pretrained/tabicl-classifier-v2-20260212.ckpt"
        sources = ROOT / "reports/tabicl_cluster_context_d02/results.json"
        sha = json.loads(sources.read_text())["sources"]["checkpoint"]
        model = TabICLClassifier(model_path=weight, checkpoint_version=weight.name, kv_cache=False, **common)
    with weight.open("rb") as source:
        assert hashlib.file_digest(source, "sha256").hexdigest() == sha
    started = time.perf_counter()
    model.fit(x.iloc[support], y[support])
    np.testing.assert_array_equal(model.classes_, [0, 1])
    assert model.n_samples_in_ == len(support)
    both = model.predict_proba(x.iloc[query])
    assert both.shape == (len(query), 2) and np.isfinite(both).all() and ((both >= 0) & (both <= 1)).all()
    np.testing.assert_allclose(both.sum(axis=1), 1., atol=3e-6)
    p = both[:, 1].astype(float)
    assert np.ptp(p) > 0
    runtime = dict(seconds=round(time.perf_counter() - started, 2),
                   rss_peak_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
                   rows=len(query), support=len(support), probability_min=float(p.min()),
                   probability_max=float(p.max()), device="cpu", threads=1, torch=str(torch.__version__))
    split = "full" if k == "full" else f"fold{k}"
    tag = f"smoke_{name}" if smoke else f"{split}_{name}"
    if members != 1:
        tag += f"_{members}"
    np.savez_compressed(ART / f"{tag}.npz", support=support, query=query, support_ids=ids[support],
                        query_ids=ids[query], p=p)
    (REPORT / f"{tag}.json").write_text(json.dumps(runtime, indent=2) + "\n")
    print(tag, runtime, flush=True)


def paired(y, a, b):
    old, new = (a >= .5) == y, (b >= .5) == y
    return dict(rows=len(y), before_correct=int(old.sum()), after_correct=int(new.sum()),
                before_accuracy=float(old.mean()), after_accuracy=float(new.mean()), repairs=int((new & ~old).sum()),
                harms=int((old & ~new).sum()), net=int(new.sum() - old.sum()),
                before_log_loss=log_loss(y, a), after_log_loss=log_loss(y, b),
                before_auc=roc_auc_score(y, a), after_auc=roc_auc_score(y, b))


def summarize(members, folds):
    from scored_context_incumbent import load_representation
    ids, y, incumbent, known, later = load_representation()
    scores = []
    cache_comparisons = {}
    for k in folds:
        suffix = "" if members == 1 else f"_{members}"
        original = CONTROL / f"fold{k}_ordinary.npz"
        with np.load(ART / f"fold{k}_tababax{suffix}.npz") as a, np.load(original) as archived:
            q = a["query"]
            np.testing.assert_array_equal(ids[q], a["query_ids"])
            for key, archived_key in (("query", "ask"), ("support", "support"), ("support_ids", "support_ids")):
                np.testing.assert_array_equal(a[key], archived[archived_key])
            assert known[q].all() and np.all(later[q] == (k == 4))
            if members == 1:
                with np.load(ART / f"fold{k}_tabicl.npz") as c:
                    np.testing.assert_array_equal(a["support"], c["support"])
                    np.testing.assert_array_equal(q, c["query"])
                    cc = c["p"]
                cache_comparisons[k] = dict(max_abs=float(np.max(np.abs(cc - archived["p"]))),
                                            flips=int(np.sum((cc >= .5) != (archived["p"] >= .5))))
            else:
                cache = ROOT / "artifacts/tabicl_eight_view_d03" / f"fold{k}_ordinary.npz"
                with np.load(cache) as c:
                    np.testing.assert_array_equal(q, c["query"])
                    assert int(c["members"]) == members and str(c["device"]) == "cpu"
                    with original.open("rb") as source:
                        assert hashlib.file_digest(source, "sha256").hexdigest() == str(c["source_hash"])
                    cc = c["p"]
            aa = a["p"]
            pp = incumbent[q]
            lp, la, lc = (logit(np.clip(p, .001, .999)) for p in (pp, aa, cc))
            update = expit(lp + .5 * (la - lc))
            scores.append((k, q, cc, aa, pp, update))
    outputs = {}
    scopes = [("later_fold4" if k == 4 else f"early_fold{k}", [i]) for i, k in enumerate(folds)]
    scopes.append(("combined", range(len(folds))))
    for name, indices in scopes:
        q, cc, aa, pp, update = (np.concatenate([scores[i][j] for i in indices]) for j in range(1, 6))
        assert len(np.unique(q)) == len(q)
        outputs[name] = dict(tababax_vs_tabicl=paired(y[q], cc, aa),
                             half_native_difference_on_59298023=paired(y[q], pp, update))
    report = dict(folds=folds, n_estimators=members, support_per_fold=2048, seed=441,
                  reference_id="59298023", results=outputs)
    if cache_comparisons:
        report["tabicl_cpu_vs_archived_mps"] = cache_comparisons
    filename = "results.json" if members == 1 else f"results_{members}.json"
    if len(folds) == 5:
        np.testing.assert_array_equal(np.sort(np.concatenate([x[1] for x in scores])), np.flatnonzero(known))
        filename = f"results_{members}_all.json"
    (REPORT / filename).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["tababax", "tabicl", "summary"])
    parser.add_argument("--fold", choices=["0", "1", "2", "3", "4", "full"], default="4")
    parser.add_argument("--members", type=int, choices=[1, 8], default=1)
    parser.add_argument("--all-folds", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        if args.model == "summary":
            summarize(args.members, [4, 0, 1, 2, 3] if args.all_folds else [4, 0])
        else:
            fold = "full" if args.fold == "full" else int(args.fold)
            infer(args.model, fold, args.smoke, args.members)
