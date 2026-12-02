"""Decompose each passenger outcome into three observable training subgroups."""
import argparse
import json
import sys

import numpy as np
from scipy.special import expit, logit
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import torch

from run import ROOT, DESIGN, load_manifest, model_factory
sys.path.insert(0, str(ROOT))
from experiments.xrfm_d02.evaluate import encode
from scored_context_incumbent import load_cluster


def measure(base, p, y):
    changed = (base >= .5) != (p >= .5)
    right = (p >= .5) == y
    return dict(rows=len(y), correct=int(right.sum()), fixed=int((changed & right).sum()),
                harmed=int((changed & ~right).sum()),
                log_loss=float(-np.log(np.where(y, p, 1-p).clip(1e-8)).mean()))


def sublabels(features, y, seed):
    labels = np.empty(len(y), int)
    for outcome in (0, 1):
        rows = y == outcome
        model = KMeans(n_clusters=3, random_state=seed, n_init=10)
        labels[rows] = 3 * outcome + model.fit_predict(features[rows])
    randomized = labels.copy()
    rng = np.random.default_rng(seed)
    for outcome in (0, 1):
        matched = y == outcome
        randomized[matched] = rng.permutation(labels[matched])
    np.testing.assert_array_equal(np.bincount(labels), np.bincount(randomized))
    return {"binary": y, "class_clusters": labels, "class_shuffle": randomized}


def run(all_folds):
    torch.set_num_threads(2)
    factory = model_factory("causilo")
    from causilo.v1_5.data.context_sampling import sample_context_rows
    fields, y, group, ids = load_manifest()
    n = len(y)
    check, truth, parent, known, later = load_cluster()
    np.testing.assert_array_equal(ids, check)
    np.testing.assert_array_equal(y, truth)
    cache = ROOT / "artifacts/causilo_outcome_subclasses_d02"
    cache.mkdir(exist_ok=True)
    report = ROOT / "reports/causilo_outcome_subclasses_d02"
    report.mkdir(exist_ok=True)
    with np.load(DESIGN / "design.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        fold, held = z["folds"][0], z["reserved"]
    results = {}
    for k in ((4, 0, 1, 2, 3) if all_folds else (4, 0)):
        train = np.flatnonzero(~held[:n] & (fold[:n] != k))
        query = np.flatnonzero(known & (fold[:n] == k))
        selected = train[sample_context_rows(len(train), 2048, seed=441, member_index=0, labels=y[train])]
        assert not np.isin(group[selected], group[np.r_[query, np.flatnonzero(later)]]).any()
        x, _ = encode(fields, selected)
        variants = sublabels(x[selected], y[selected], 1768)
        scores = {}
        for tag, labels in variants.items():
            path = cache / f"fold{k}_{tag}.npz"
            if not path.exists():
                model = factory()
                model.fit(fields.iloc[selected], labels)
                p = model.predict_proba(fields.iloc[query])
                positive = model.classes_ == 1 if tag == "binary" else model.classes_ >= 3
                np.savez_compressed(path, selected=selected, labels=labels, ids=ids[query], p=p[:, positive].sum(axis=1))
                del model
            with np.load(path) as source:
                np.testing.assert_array_equal(source["selected"], selected)
                np.testing.assert_array_equal(source["labels"], labels)
                np.testing.assert_array_equal(source["ids"], ids[query])
                scores[tag] = source["p"]
        p0, p1, sham = (scores[name] for name in ("binary", "class_clusters", "class_shuffle"))
        before = parent[query]
        odds = [logit(p.clip(1e-6, 1.-1e-6)) for p in (before, p0, p1, sham)]
        results[k] = {"context_subclass_counts": np.bincount(variants["class_clusters"]).tolist(),
                      "binary": measure(p0, p0, y[query]), "clusters_vs_binary": measure(p0, p1, y[query]),
                      "clusters_vs_shuffle": measure(sham, p1, y[query]),
                      "half_vs_binary": measure(before, expit(odds[0] + .5*(odds[2] - odds[1])), y[query]),
                      "half_vs_shuffle": measure(before, expit(odds[0] + .5*(odds[2] - odds[3])), y[query])}
        print(k, results[k], flush=True)
    name = "all" if all_folds else "pilot"
    (report / f"{name}.json").write_text(json.dumps(dict(reference=59258194,
        design="Use a Causilo light classifier on 2048 matched context rows. Split each true outcome into "
               "three KMeans subtypes using only the context rows and unlabelled fields; at prediction sum native "
               "probabilities within each outcome. Controls use ordinary binary labels or matched random "
               "subclass assignment within each outcome. Folds leave entire bookings out.", results=results), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    with threadpool_limits(2):
        run(parser.parse_args().all)
