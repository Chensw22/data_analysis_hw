"""Select regional TabICL support to minimize the variance of local probability estimates."""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_hierarchical_regions_d04 import worker as hierarchy
from experiments.tabicl_nested_reliability_d04.run import native
from scored_context_incumbent import ART, load_crossed_region, representation_contexts

OUT = ART / "tabicl_prediction_variance_d04"
REPORT = ROOT / "reports" / OUT.name


def design(coords, labels, region, seed):
    center = coords[region].mean(axis=0)
    distance = np.sum((coords - center) ** 2, axis=1)
    pool = np.argsort(distance, kind="stable")[:3072]
    local = coords[pool]
    mean, scale = local.mean(0), np.maximum(local.std(0), 1e-6)
    z = (local - mean) / scale
    target = (coords[region] - mean) / scale
    model = LogisticRegression(C=1., max_iter=250, tol=1e-6).fit(z, labels[pool])
    p = model.predict_proba(z)[:, 1]
    u = model.predict_proba(target)[:, 1]
    z = np.column_stack([z, np.ones(len(z))])
    target = np.column_stack([target, np.ones(len(target))])
    derivatives = target * (u * (1-u))[:, None]
    moment = derivatives.T @ derivatives / len(target)
    rows = z * np.sqrt(p * (1-p))[:, None]

    # Each annulus keeps 512 passengers, with the same outcome counts in both arms.
    bins = 2 * (np.arange(len(pool)) // 768) + labels[pool].astype(int)
    counts = np.bincount(bins, minlength=8)
    keep = np.empty_like(counts)
    keep[::2] = np.rint(counts[::2] * (2/3)).astype(int)
    keep[1::2] = 512 - keep[::2]
    prior = np.eye(z.shape[1])
    active = np.ones(len(pool), bool)
    for step in range(1, 17):
        inverse = np.linalg.inv(prior + rows[active].T @ rows[active])
        live_rows = rows[active]
        transformed = live_rows @ inverse
        leverage = np.sum(transformed * live_rows, axis=1)
        assert leverage.max() < 1
        cost = np.full(len(rows), np.inf)
        cost[active] = np.sum((transformed @ moment) * transformed, axis=1) / (1 - leverage)
        remaining = counts - (counts - keep) * step // 16
        for j in range(8):
            eligible = np.flatnonzero(active & (bins == j))
            remove = len(eligible) - remaining[j]
            active[eligible[np.argsort(cost[eligible], kind="stable")[:remove]]] = False
    chosen = np.flatnonzero(active)
    rng = np.random.default_rng(seed)
    random = np.concatenate([rng.choice(np.flatnonzero(bins == j), keep[j], replace=False)
                             for j in range(8)])
    for a in (chosen, random):
        np.testing.assert_array_equal(np.bincount(bins[a], minlength=8), keep)
        assert len(np.unique(a)) == 2048
    def variance(a):
        return float(np.trace(np.linalg.solve(prior + rows[a].T @ rows[a], moment)))
    return pool[chosen], pool[random], [variance(chosen), variance(random)]


def forecast(tag, ids, y, q, full):
    x, truth, roster, train, held, _, closest, route, source = hierarchy.inputs(tag)
    for left, right in ((truth, y), (roster, ids), (held, q)):
        np.testing.assert_array_equal(left, right)
    hierarchy.geometry(tag)
    with np.load(hierarchy.OUT / f"{tag}_geometry.npz") as geo:
        assert geo["source_hash"].item() == source
        np.testing.assert_array_equal(geo["train"], train)
        np.testing.assert_array_equal(geo["parent"], route)
        coords, train_region = geo["coords"][:len(train)], geo["parent_train"]
    scores = np.full((1 if full else 2, len(q)), np.nan)
    effects = []
    for c in range(6):
        treated, control, uncertainty = design(coords, y[train], train_region == c, 4817+c)
        effects.append(uncertainty)
        for arm, selected in enumerate((treated, control)[:len(scores)]):
            s = np.sort(train[selected])
            mask = route == c
            scores[arm, mask] = native(OUT / f"{tag}_{c}_{arm}.npz", x, y, ids, s, q[mask])
        assert len(np.intersect1d(train[treated], closest[c])) >= 1024
    assert np.isfinite(scores).all()
    return scores, effects


def main():
    torch.set_num_threads(1)
    ids, y, parent, known, late = load_crossed_region()
    n = len(y)
    contexts = list(representation_contexts(ids, n, known))
    oof = np.full((4, n), np.nan)
    report = dict(reference=59326492, folds={},
                  method="In each of the six original PC regions, take the nearest 3072 training passengers. Estimate a ridge-logistic probability surface. Remove observations in sixteen batches by the smallest Sherman-Morrison increase in average delta-method probability variance over the region's training passengers. Keep identical class counts in each of four distance annuli in a random control of the same size. Fit four native TabICL members on each set of 2048 passengers. Transfer one quarter of the designed versus original regional log-odds difference.",
                  gate="Stop the two-fold pilot if neither native improvement over random nor transferred improvement over the scored parent is positive. Require both five-fold gains plus a nonnegative late fold or three positive folds to export.")
    for k in (4, 0, 1, 2, 3, "full"):
        full = k == "full"
        tag = "full" if full else f"fold{k}"
        q, _, old = contexts[-1 if full else k]
        arms, effects = forecast(tag, ids, y, q, full)
        score = replay(parent[q], old, arms[0], .25, 1e-7)
        if full:
            report["changed_vs_59326492"] = int(((score >= .5) != (parent[q] >= .5)).sum())
            freeze(ids[q], parent[q], old, arms[0], score, report,
                   version="rank_first_prediction_variance_support", weight=.25)
            return
        oof[:, q] = [score, arms[0], arms[1], old]
        valid = np.isfinite(oof[0])
        report["folds"][k] = dict(delta=comparison(y[q], parent[q], score),
                                  designed_random_probability_variance=effects)
        report["pooled"] = comparison(y[valid], parent[:n][valid], oof[0, valid])
        report["native_over_random"] = comparison(y[valid], oof[2, valid], oof[1, valid])
        report["native_over_original"] = comparison(y[valid], oof[3, valid], oof[1, valid])
        report["later"] = comparison(y[late], parent[:n][late], oof[0, late])
        gains = [report[key]["net"] for key in ("pooled", "native_over_random")]
        stop = k == 0 and max(gains) <= 0
        if k == 3:
            np.testing.assert_array_equal(valid, known)
            positive = sum(f["delta"]["net"] > 0 for f in report["folds"].values())
            stop = min(gains) <= 0 or (report["later"]["net"] < 0 and positive < 3)
        report["status"] = "retired" if stop else ("eligible" if k == 3 else "running")
        (REPORT / "results.json").write_text(json.dumps(report, indent=2)+"\n")
        print(tag, gains, report["status"], flush=True)
        if stop:
            return


if __name__ == "__main__":
    for folder in (OUT, REPORT):
        folder.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
