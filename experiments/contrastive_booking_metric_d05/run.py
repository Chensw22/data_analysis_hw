"""Retrieve foundation-model contexts in directions stable to permutations of the donor labels."""

from pathlib import Path
import json
import sys

import numpy as np
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.tabicl_class_name_geometry_d04.compare_scored import CONTROL, region_scores
from experiments.tabicl_hierarchical_regions_d04 import worker
from experiments.tabicl_nested_reliability_d04.run import native
from experiments.tabicl_row_representation_d03.run import estimator, representations
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "contrastive_booking_metric_d05"
REPORT = ROOT / "reports" / OUT.name
VERSION = "rank_first_contrastive_booking_metric"
METHOD = (
    "Keep the scored 2048 anchor rows and three archived true/permuted label vectors. Fit a 64-dimensional "
    "basis on the training rows' true-minus-permuted representations. Project the difference between "
    "two permuted encodings into that same basis to estimate noise covariance. Keep the 32 directions "
    "of highest generalized signal-to-noise variance after shrinking noise halfway to isotropy. Match "
    "the original scale against the ordinary row coordinates and refit six native regional experts. "
    "The comparison rotates the noise axes while preserving their entire spectrum. Replace the "
    "scored label-sensitive regional term at its original one-quarter coefficient."
)


def projection(signal, noise, n):
    pca = PCA(n_components=64, svd_solver="randomized", random_state=441).fit(signal[:n])
    s = pca.transform(signal).astype(float)
    b = noise[:n] @ pca.components_.T
    cov = np.cov(b, rowvar=False)
    shrunk = 0.5 * cov + np.eye(len(cov)) * (0.5 * np.trace(cov) / len(cov))
    rot, _ = np.linalg.qr(np.random.default_rng(441).normal(size=cov.shape))
    results, eigens = [], []
    cov_s = np.cov(s[:n], rowvar=False)
    for background in (shrunk, rot @ shrunk @ rot.T):
        ev, w = eigh(cov_s, background)
        w = w[:, -32:]
        np.testing.assert_allclose(w.T @ background @ w, np.eye(32), atol=1e-8)
        np.testing.assert_allclose(w.T @ cov_s @ w, np.diag(ev[-32:]), atol=1e-7, rtol=1e-7)
        score = s @ w
        scale = np.sqrt(np.mean(np.sum(score[:n] ** 2, axis=1)))
        results.append(score / scale)
        eigens.append(ev[-32:])
    return results, eigens


def make_plan(tag, x, ids, y, t, q, anchor, parent_hash):
    path = OUT / f"{tag}_plan.npz"
    src = ART / CONTROL / f"{tag}_geometry.npz"
    basefile = worker.OUT / f"{tag}_geometry.npz"
    source_hash = sha256(src)
    with np.load(src) as ref:
        for key, value in (("train", t), ("q", q), ("anchor", anchor), ("source", parent_hash)):
            np.testing.assert_array_equal(ref[key], value)
        labels = ref["labels"]
        np.testing.assert_array_equal(labels[0], y[anchor])
        np.testing.assert_array_equal(np.sort(labels, axis=1), np.tile(np.sort(y[anchor]), (3, 1)))
    if not path.exists():
        with np.load(basefile) as g:
            assert g["source_hash"].item() == parent_hash
            base = g["coords"]
        base /= np.sqrt(np.mean(np.sum(base[: len(t)] ** 2, axis=1)))
        rows = np.r_[t, q]
        hidden = []
        for target in labels:
            model = estimator(1, "repr")
            model.fit(x.iloc[anchor], target)
            assert model.model_.col_embedder.target_aware
            hidden.append(representations(model, x, rows))
            del model
        spaces, eigen = projection(hidden[0] - hidden[1], hidden[2] - hidden[1], len(t))
        del hidden
        supports, routes = [], []
        for metric in spaces:
            space = np.c_[base, metric]
            km = KMeans(n_clusters=6, n_init=10, algorithm="lloyd", random_state=441).fit(space[: len(t)])
            dist = km.transform(space[: len(t)])
            supports.append([np.sort(t[np.argsort(v, kind="stable")[:2048]]) for v in dist.T])
            routes.append(km.predict(space[len(t) :]))
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            ids=ids[rows],
            q=q,
            train=t,
            anchor=anchor,
            source=source_hash,
            base=sha256(basefile),
            supports=supports,
            routes=routes,
            eigen=eigen,
            coordinates=np.float32(spaces),
        )
        tmp.replace(path)
    with np.load(path) as z:
        np.testing.assert_array_equal(z["ids"], ids[np.r_[t, q]])
        assert z["source"].item() == source_hash and z["base"].item() == sha256(basefile)
        return z["supports"], z["routes"]


def forecast(tag, ids, y, control):
    x, truth, roster, t, q, anchor, _, _, source = worker.inputs(tag)
    np.testing.assert_array_equal(roster, ids)
    np.testing.assert_array_equal(y, truth)
    supports, routes = make_plan(tag, x, ids, y, t, q, anchor, source)
    old = region_scores(CONTROL, tag, 0, ids, y, q)
    forecasts = []
    for arm in range(2 if control else 1):
        p = np.full(len(q), np.nan)
        for c, s in enumerate(supports[arm]):
            assert np.isin(s, t).all() and len(np.unique(s)) == 2048
            selected = routes[arm] == c
            p[selected] = native(OUT / f"{tag}_{arm}_{c}.npz", x, y, ids, s, q[selected])
        assert np.isfinite(p).all()
        forecasts.append(p)
    return q, old, *forecasts


def main():
    ids, y, best, known, later = load_booking_conformity()
    report = dict(
        reference=59376537,
        method=METHOD,
        folds={},
        gate="After folds 4 and 0, continue if either native or transferred accuracy improves. Export after five folds only with positive transfer versus both the parent and the rotated-covariance control, plus a nonnegative later fold or three improving folds.",
    )
    oof = np.full((4, len(y)), np.nan)
    for k in (4, 0, 1, 2, 3, "full"):
        full = k == "full"
        tag = "full" if full else f"fold{k}"
        q, old, real, *control = forecast(tag, ids, y, not full)
        pred = replay(best[q], old, real, 0.25, 1e-7)
        if full:
            np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
            report["changed_test"] = int(np.sum((pred >= 0.5) != (best[q] >= 0.5)))
            freeze(ids[q], best[q], old, real, pred, report, version=VERSION, weight=0.25)
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            return
        oof[:, q] = [pred, replay(best[q], old, control[0], 0.25, 1e-7), old, real]
        m = np.isfinite(oof[0])
        report["folds"][k] = comparison(y[q], best[q], pred)
        report["all"] = comparison(y[m], best[: len(y)][m], oof[0, m])
        report["native"] = comparison(y[m], oof[2, m], oof[3, m])
        report["control"] = comparison(y[m], oof[1, m], oof[0, m])
        report["later"] = comparison(y[later], best[: len(y)][later], oof[0, later])
        net = [report[s]["net"] for s in ("all", "native", "control")]
        stop = k == 0 and max(net[:2]) <= 0
        if k == 3:
            np.testing.assert_array_equal(m, known)
            stop = (
                net[0] <= 0
                or net[2] <= 0
                or (report["later"]["net"] < 0 and sum(v["net"] > 0 for v in report["folds"].values()) < 3)
            )
        report["status"] = "retired" if stop else ("eligible" if k == 3 else "running")
        (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(tag, report["status"], net, flush=True)
        if stop:
            return


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(1):
        if len(sys.argv) == 2:
            tag = sys.argv[1]
            x, y, ids, t, q, anchor, _, _, source = worker.inputs(tag)
            make_plan(tag, x, ids, y, t, q, anchor, source)
        else:
            main()
