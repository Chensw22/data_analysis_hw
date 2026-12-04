"""Use booking-held teacher decisions only in the supervision for TabICL context retrieval."""
from pathlib import Path
import json
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_row_representation_d03.run import estimator, representations
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_crossed_region, representation_contexts

OUT = ART / "tabicl_teacher_geometry_d04"
REPORT = ROOT / "reports" / OUT.name


def supervision(tag, ids, y, train, anchor):
    path = ART / "tabicl_support_prevalence_d04" / f"{tag}_teacher.npz"
    groups = np.array([p[:4] for p in ids[train]])
    with np.load(path) as saved:
        for key in ("support", "train"):
            np.testing.assert_array_equal(saved[key], ids[train])
        splitter = GroupKFold(3, shuffle=True, random_state=441)
        for i, (grow, held) in enumerate(splitter.split(train, groups=groups)):
            assert not np.isin(groups[grow], groups[held]).any()
            assert (saved["inner"][held] == i).all()
        pos = np.searchsorted(train, anchor)
        np.testing.assert_array_equal(train[pos], anchor)
        decision = (saved["scores"][pos] >= .5).astype(int)
    rng = np.random.default_rng(441)
    displaced = decision.copy()
    for target in (0, 1):
        rows = np.flatnonzero(y[anchor] == target)
        displaced[rows] = rng.permutation(decision[rows])
    real, placebo = [2*y[anchor]+bit for bit in (decision, displaced)]
    np.testing.assert_array_equal(np.bincount(real), np.bincount(placebo))
    assert np.unique(real).size == 4 and not np.array_equal(real, placebo)
    return real, placebo, sha256(path)


def forecast(tag, mode, x, y, ids, train, q, anchor, supervision, provenance):
    plan = OUT / f"{tag}_{mode}_geometry.npz"
    if not plan.exists():
        encoder = estimator(1, "repr")
        encoder.fit(x.iloc[anchor], supervision)
        assert encoder.model_.col_embedder.target_aware
        np.testing.assert_array_equal(encoder.classes_, np.arange(4))
        h = representations(encoder, x, np.r_[train, q])
        pca = PCA(n_components=32, svd_solver="randomized", random_state=441).fit(h[:len(train)])
        coords = pca.transform(h).astype(np.float64)
        region = KMeans(n_clusters=6, n_init=10, random_state=441, algorithm="lloyd").fit(coords[:len(train)])
        distances = region.transform(coords[:len(train)])
        supports = [np.sort(train[np.argsort(d, kind="stable")[:2048]]) for d in distances.T]
        route = region.predict(coords[len(train):])
        tmp = plan.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, anchor=ids[anchor], supervision=supervision, train=ids[train],
                            query=ids[q], supports=supports, route=route, provenance=provenance)
        tmp.replace(plan)
    with np.load(plan) as data:
        for key, expected in (("anchor", ids[anchor]), ("supervision", supervision), ("train", ids[train]),
                              ("query", ids[q]), ("provenance", provenance)):
            np.testing.assert_array_equal(data[key], expected)
        supports, route = data["supports"], data["route"]
    assert len(supports) == 6 and np.isin(route, np.arange(6)).all()
    prob = np.full(len(q), np.nan)
    for c, s in enumerate(supports):
        selected = q[route == c]
        path = OUT / f"{tag}_{mode}_{c}.npz"
        assert len(np.unique(s)) == 2048 and np.isin(s, train).all()
        if not path.exists():
            p = np.empty(len(selected))
            if len(selected):
                expert = estimator(4, False)
                expert.fit(x.iloc[s], y[s])
                np.testing.assert_array_equal(expert.classes_, [0, 1])
                for i in range(0, len(selected), 256):
                    subset = selected[i:i+256]
                    p[i:i+len(subset)] = expert.predict_proba(x.iloc[subset])[:, 1]
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, training=ids[s], labels=y[s], ids=ids[selected], p=p)
            tmp.replace(path)
        with np.load(path) as data:
            for key, expected in (("ids", ids[selected]), ("training", ids[s]), ("labels", y[s])):
                np.testing.assert_array_equal(data[key], expected)
            prob[route == c] = data["p"]
    assert np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all()
    return prob


def main():
    torch.set_num_threads(1)
    ids, y, champion, known, late = load_crossed_region()
    contexts = list(representation_contexts(ids, len(y), known))
    scores = np.full((4, len(y)), np.nan)
    report = dict(reference=59326492, folds={},
                  method="Cross the binary transport label with a CatBoost decision predicted on an inner held booking. Fit the target-aware TabICL column encoder on those four anchor classes. Apply the original 32-component PCA, six-region and 2048-nearest selection, then fit four-view binary experts on true transport labels. Add a quarter of the new-versus-original regional log odds. Control permutes teacher decisions within each true anchor class, preserving the exact four class sizes.",
                  gate="Stop after two folds if native and transferred pooled gains are both nonpositive. At five folds require improved accuracy against the scored parent and the permuted control, plus a nonnegative late fold or three positive folds.")
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        q, _, old = contexts[-1 if k == "full" else k]
        x, truth, roster, train, held, anchor, _, _, _ = inputs(tag)
        for a, b in ((truth, y), (roster, ids), (held, q)):
            np.testing.assert_array_equal(a, b)
        real, placebo, source = supervision(tag, ids, y, train, anchor)
        new = forecast(tag, "real", x, y, ids, train, q, anchor, real, source)
        candidate = replay(champion[q], old, new, .25, 1e-7)
        if k == "full":
            report["changed_vs_59326492"] = int(((candidate >= .5) != (champion[q] >= .5)).sum())
            freeze(ids[q], champion[q], old, new, candidate, report,
                   version="rank_first_tabicl_teacher_conditioned_geometry", weight=.25)
            return
        control = forecast(tag, "permuted", x, y, ids, train, q, anchor, placebo, source)
        null = replay(champion[q], old, control, .25, 1e-7)
        scores[:, q] = [old, new, candidate, null]
        obs = np.isfinite(scores[2])
        report["folds"][k] = dict(delta=comparison(y[q], champion[q], candidate),
                                  control=comparison(y[q], null, candidate))
        report["all"] = comparison(y[obs], champion[:len(y)][obs], scores[2, obs])
        report["native"] = comparison(y[obs], scores[0, obs], scores[1, obs])
        report["control"] = comparison(y[obs], scores[3, obs], scores[2, obs])
        report["later"] = comparison(y[late], champion[:len(y)][late], scores[2, late])
        stop = k == 0 and max(report[key]["net"] for key in ("all", "native")) <= 0
        if k == 3:
            np.testing.assert_array_equal(obs, known)
            positive = sum(v["delta"]["net"] > 0 for v in report["folds"].values())
            stop = (min(report[key]["net"] for key in ("all", "control")) <= 0
                    or (report["later"]["net"] < 0 and positive < 3))
        report["status"] = "retired" if stop else ("eligible" if k == 3 else "running")
        (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(tag, report["all"]["net"], report["control"]["net"], report["status"], flush=True)
        if stop:
            return


if __name__ == "__main__":
    for folder in (OUT, REPORT):
        folder.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
