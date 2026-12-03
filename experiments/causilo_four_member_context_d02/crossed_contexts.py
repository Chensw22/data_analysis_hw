"""Cross the four fixed support samples with all four native feature views."""
import gc
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy.special import expit, logit
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_four_member_context_d02 import run as original
from experiments.causilo_four_member_context_d02.wider_pool import combine
from scored_context_incumbent import load_four_member
from causilo.v1_5.execution import fit

STUDY = "causilo_crossed_contexts_d03"
ART = ROOT / "artifacts" / STUDY
REPORT = ROOT / "reports" / STUDY


def predict_rotation(x, y, train, query, rotation, path):
    native = original.sample_context_rows
    expected = [native(len(train), 2048, seed=441, member_index=(i+rotation)%4, labels=y[train].astype(int))
                for i in range(4)]
    if not path.exists():
        seen = []
        def select(n_rows, limit, *, seed, member_index, labels):
            rows = native(n_rows, limit, seed=seed, member_index=(member_index+rotation)%4, labels=labels)
            np.testing.assert_array_equal(rows, expected[member_index])
            seen.append(member_index)
            return rows
        classifier = original.CausiloClassifier(checkpoint_path=original.RELEASE / "model.safetensors",
                        device="cpu", mode="default", random_state=441, max_context=2048, use_kv_cache=True)
        with patch.object(fit, "sample_context_rows", select):
            classifier.fit(x.iloc[train], y[train])
        assert sorted(seen) == [0, 1, 2, 3]
        probability = np.concatenate([classifier.predict_proba(x.iloc[q])[:, 1]
                                      for q in np.array_split(query, (len(query)+63)//64)])
        np.savez_compressed(path, train=train, query=query, supports=train[np.stack(expected)], p=probability)
        del classifier
        gc.collect()
    with np.load(path) as z:
        np.testing.assert_array_equal(z["train"], train)
        np.testing.assert_array_equal(z["query"], query)
        np.testing.assert_array_equal(z["supports"], train[np.stack(expected)])
        return z["p"]


def crossed(x, y, groups, train, query, prefix):
    assert not np.intersect1d(groups[train], groups[query]).size
    with np.load(original.OUT / f"{prefix}_ordinary.npz") as z:
        np.testing.assert_array_equal(z["train"], train)
        np.testing.assert_array_equal(z["query"], query)
        diagonal = z["p"]
    spot = np.linspace(0, len(query)-1, 13, dtype=int)
    smoke = predict_rotation(x, y, train, query[spot], 0, ART / f"{prefix}_native_spot.npz")
    np.testing.assert_allclose(smoke, diagonal[spot], atol=2e-5, rtol=0)
    rotations = [diagonal]
    for r in (1, 2, 3):
        rotations.append(predict_rotation(x, y, train, query, r, ART / f"{prefix}_rotate{r}.npz"))
        print(prefix, "rotation", r, flush=True)
    # The released classifier averages aligned logits, then applies the softmax.
    probability = expit(logit(np.clip(np.array(rotations, dtype=float), 1e-7, 1-1e-7)).mean(axis=0))
    return diagonal, probability


def main():
    ART.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    ids, y, best, known, later = load_four_member()
    x, truth, groups, roster = original.load_manifest()
    np.testing.assert_array_equal(ids, roster)
    np.testing.assert_array_equal(y, truth)
    n = len(y)
    with np.load(original.BANK / "design.npz") as design:
        np.testing.assert_array_equal(ids, design["ids"])
        folds, reserved = design["folds"][0, :n], design["reserved"][:n]
    result = dict(reference=59260190, method="Cross the same four 2048-row ordinary samples with all four "
                  "native ensemble views; replace only the subtracted ordinary control term. "
                  "Input rows, fitted column layout and checkpoints are fixed. Average in log-odds space.",
                  gate="Expand if the two pilots gain overall and the later fold does not lose. Full fit if "
                  "at least three folds gain and the total is positive.", folds={}, status="running")
    log = REPORT / "results.json"
    log.write_text(json.dumps(result, indent=2) + "\n")
    for k in (4, 0, 1, 2, 3):
        train = np.flatnonzero(~reserved & (folds != k))
        q = np.flatnonzero(known & (folds == k))
        if k == 4:
            np.testing.assert_array_equal(q, np.flatnonzero(later))
        diagonal, averaged = crossed(x, y, groups, train, q, f"fold{k}")
        revised = combine(best[q], diagonal, averaged)
        mask = np.ones(len(q), dtype=bool)
        result["folds"][k] = dict(champion=original.metrics(y[q], best[q], revised, mask),
                                  ordinary=original.metrics(y[q], diagonal, averaged, mask))
        gains = [f["champion"]["net"] for f in result["folds"].values()]
        if k == 0 and (gains[0] < 0 or sum(gains) <= 0):
            result["status"] = "stopped_after_pilot"
        if k == 3:
            result["status"] = "eligible" if sum(gains) > 0 and sum(g > 0 for g in gains) >= 3 else "no_release"
        log.write_text(json.dumps(result, indent=2) + "\n")
        if result["status"] == "stopped_after_pilot":
            return
    if result["status"] == "eligible":
        q = np.arange(n, len(ids))
        diagonal, averaged = crossed(x, y, groups, np.arange(n), q, "full")
        probability = combine(best[q], diagonal, averaged)
        np.savez_compressed(ART / "full_test.npz", ids=ids[q], best=best[q], diagonal=diagonal,
                            crossed=averaged, probability=probability)
        result["test_changes"] = int(((best[q] >= .5) != (probability >= .5)).sum())
        log.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(2):
        main()
