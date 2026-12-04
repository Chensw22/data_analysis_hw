"""Refit one frozen regional context using the independent Causilo seed."""
import fcntl
import resource
import sys
import time
from pathlib import Path

import numpy as np
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ART = ROOT / "artifacts"
RELEASE = ART / "causilo_d02"
sys.path.insert(0, str(RELEASE / "packages"))

TAG = "causilo_region_second_seed_d04"
SEED = 17771


def fit(split, region, verify_batch=False):
    from causilo import CausiloClassifier
    from experiments.lightpfn_d02.run import load_manifest
    from kaggle_workflow import sha256
    source_name = f"{split}_cluster{region}.npz"
    source = ART / "causilo_four_member_context_d02" / source_name
    old = ART / "causilo_eight_context_members_d03" / source_name
    features, labels, groups, ids = load_manifest()
    with np.load(source) as stored, np.load(old) as eight:
        support, query = stored["train"], stored["query"]
        np.testing.assert_array_equal(eight["q"], query)
        np.testing.assert_array_equal(eight["ids"], ids[query])
        assert eight["source_sha256"].item() == sha256(source)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as design:
        np.testing.assert_array_equal(ids, design["ids"])
        if split == "full":
            assert (query >= len(labels)).all()
        else:
            fold = int(split.removeprefix("fold"))
            assert (design["folds"][0, support] != fold).all() and not design["reserved"][support].any()
            assert (design["folds"][0, query] == fold).all() and (query < len(labels)).all()
    assert len(support) == len(np.unique(support)) == 2048 and np.max(support) < len(labels)
    assert not np.intersect1d(groups[support], groups[query]).size
    started = time.monotonic()
    probability = np.empty(0)
    if len(query):
        model = CausiloClassifier(checkpoint_path=RELEASE / "model.safetensors", device="cpu",
                                   n_estimators=8, random_state=SEED, max_context=2048, use_kv_cache=True)
        model.fit(features.iloc[support], labels[support])
        assert len(model._engine.state.dataset.ensemble.class_permutations) == 8
        blocks = np.array_split(query, (len(query) + 63) // 64)
        probability = np.concatenate([model.predict_proba(features.iloc[b])[:, 1] for b in blocks])
    assert probability.shape == query.shape and np.isfinite(probability).all()
    assert ((0 <= probability) & (probability <= 1)).all()
    path = ART / TAG / source_name
    path.parent.mkdir(exist_ok=True)
    seconds = time.monotonic() - started
    rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    if verify_batch:
        with np.load(path) as native:
            assert int(native["seed"]) == SEED and native["support_sha"].item() == sha256(source)
            np.testing.assert_array_equal(native["query"], query)
            reference = native["p"]
            np.testing.assert_allclose(probability, reference, rtol=0, atol=5e-6)
            np.testing.assert_array_equal(probability >= .5, reference >= .5)
            print("batch verification", np.max(abs(probability-reference)), seconds, rss, flush=True)
            np.savez_compressed(path.parent / "batch_check.npz", reference_sha=sha256(path), p=probability,
                                max_difference=np.max(abs(probability-reference)), original_rss=native["rss_mib"],
                                peak_rss_mib=rss, seconds=seconds, member_batch=2)
        return
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, support=support, query=query, ids=ids[query], p=probability,
                        support_sha=sha256(source), reference_sha=sha256(old), seed=SEED, members=8,
                        rss_mib=rss, seconds=seconds)
    temp.replace(path)
    print(split, region, len(query), round(seconds, 1), rss, flush=True)


if __name__ == "__main__":
    verify = "--verify-batch" in sys.argv
    with (ART / "causilo_regional_fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        import torch
        from threadpoolctl import threadpool_limits
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        batch = 2 if verify or (ART / TAG / "batch_check.npz").exists() else 8
        with threadpool_limits(2), patch("causilo.v1_5.execution.direct._ENSEMBLE_BATCH_SIZE", batch):
            fit(sys.argv[1], int(sys.argv[2]), verify)
