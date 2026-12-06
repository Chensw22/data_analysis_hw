"""Read the classwise residuals of a joint local reconstruction in FlexTab's semantic space."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.flextab_semantic_density_d06.run import inputs, SOURCE
from experiments.incumbent_evidence_calibration_d05.run import fit
from experiments.receipt_index_directions_d05.run import get_rows, teacher, odds
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

REPORT = ROOT / "reports/flextab_semantic_reconstruction_d06"
OUT = ROOT / "artifacts/flextab_semantic_reconstruction_d06"


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def neighborhood(support, ask, groups, y, check):
    pca = PCA(n_components=32, svd_solver="full").fit(support)
    def project(a):
        return unit(np.column_stack((unit(pca.transform(a)), np.ones(len(a)))))
    d, targets = project(support), project(ask)
    _, sizes = np.unique(groups, return_counts=True)
    count = min(64, len(sizes))
    distances, indices = cKDTree(d).query(targets, k=min(len(d), count * sizes.max()))
    near = np.empty((len(ask), count), dtype=int)
    for i, ranked in enumerate(indices):
        _, first = np.unique(groups[ranked], return_index=True)
        near[i] = np.sort(first)[:count]
    dist = np.take_along_axis(distances, near, axis=1)
    neighbors = np.take_along_axis(indices, near, axis=1)
    # Coefficients depend only on feature geometry; the labels enter in the reconstruction below.
    radial = np.exp(-np.square(dist / np.maximum(dist[:, -1:], 1e-12)))
    votes = (0.5 + (radial * y[neighbors]).sum(1)) / (1 + radial.sum(1))
    outputs = np.empty((len(targets), 3))
    outputs[:, 0] = odds(votes)
    rng = np.random.default_rng(201714)
    for start in range(0, len(targets), 64):
        part = slice(start, start + 64)
        x = targets[part]
        bank = d[neighbors[part]]
        labels = y[neighbors[part]]
        bt = bank.swapaxes(1, 2)
        cov = bt @ bank + .25 * np.eye(d.shape[1])
        a = (bank @ np.linalg.solve(cov, x[..., None]))[..., 0]
        if check and start == 0:
            ref = np.linalg.solve(bank[0] @ bank[0].T + .25 * np.eye(count), bank[0] @ x[0])
            np.testing.assert_allclose(a[0], ref, atol=2e-12)
            np.testing.assert_equal(np.unique(groups[neighbors[0]]).size, count)
        placebo = a.copy()
        for cols in np.array_split(np.arange(count), 8):
            perm = rng.permuted(np.broadcast_to(cols, (len(x), len(cols))), axis=1)
            placebo[:, cols] = np.take_along_axis(a, perm, axis=1)
        for j, coefficients in enumerate((a, placebo), 1):
            residuals = []
            for value in (0, 1):
                estimate = np.einsum("nk,nkd->nd", coefficients * (labels == value), bank)
                residuals.append(np.linalg.norm(x - estimate, axis=1).clip(1e-10))
            outputs[part, j] = np.log(residuals[0] / residuals[1])
    return outputs


def predict(tag, ids, y):
    s, q, embedding, _ = inputs(tag, ids, y)
    outer = "fold4" if tag == "benchmark" else tag
    t, orig = get_rows(outer)
    tree, source = teacher(outer, ids, t, orig)
    prior = np.full(len(ids), np.nan)
    prior[np.r_[t, orig]] = odds(tree)
    assert np.isfinite(prior[np.r_[s, q]]).all()
    g = ids[s].astype("U4")
    folds = GroupKFold(3, shuffle=True, random_state=7901).split(s, groups=g)
    pooled = np.zeros((3, len(q)))
    for train, cal in folds:
        ask = np.r_[cal, np.arange(len(s), len(s) + len(q))]
        assert not np.isin(g[train], np.r_[g[cal], ids[q].astype("U4")]).any()
        evidence = neighborhood(embedding[train], embedding[ask], g[train], y[s[train]], tag == "benchmark")
        z = (evidence - evidence[:len(cal)].mean(0)) / evidence[:len(cal)].std(0).clip(.01)
        for k, cols in enumerate(([0], [0, 1], [0, 2])):
            x = np.column_stack((np.ones(len(z)), z[:, cols]))
            coef = fit(x[:len(cal)], prior[s[cal]], y[s[cal]])
            pooled[k] += (prior[q] + x[len(cal):] @ coef) / 3
    path = OUT / f"{tag}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, ids=ids[q], q=q, p=expit(pooled), tree=source, embedding=sha256(SOURCE / path.name),
                        protocol=sha256(REPORT / "protocol.json"))
    tmp.replace(path)


def load(tag, ids):
    path = OUT / f"{tag}.npz"
    with np.load(path) as saved:
        q, p = saved["q"], saved["p"]
        np.testing.assert_array_equal(saved["ids"], ids[q])
        assert saved["embedding"].item() == sha256(SOURCE / path.name)
        assert saved["protocol"].item() == sha256(REPORT / "protocol.json")
        assert p.shape == (3, len(q)) and np.isfinite(p).all()
    return q, p


def report(ids, y, pool, known, later):
    scores = np.full((3, len(y)), np.nan)
    result = dict(protocol=sha256(REPORT / "protocol.json"), folds={})
    for i in range(5):
        q, pred = load(f"fold{i}", ids)
        assert np.isnan(scores[:, q]).all()
        scores[:, q] = pred
        result["folds"][str(i)] = comparison(y[q], pool[q], replay(pool[q], pred[0], pred[1], .25, 1e-7))
    np.testing.assert_array_equal(np.isfinite(scores), np.broadcast_to(known, scores.shape))
    for scope, q in (("overall", np.flatnonzero(known)), ("later", np.flatnonzero(later))):
        b, real, sham = scores[:, q]
        result[scope] = {name: dict(native=comparison(y[q], b, p),
                                    transfer=comparison(y[q], pool[q], replay(pool[q], b, p, .25, 1e-7)))
                         for name, p in (("real", real), ("control", sham))}
    real, sham = result["overall"]["real"], result["overall"]["control"]
    native = real["native"]
    result["eligible"] = (real["transfer"]["net"] > max(0, sham["transfer"]["net"])
                          and result["later"]["real"]["transfer"]["net"] >= 0
                          and (native["net"] > 0 or native["after_log_loss"] < native["before_log_loss"]))
    if result["eligible"] and (OUT / "full.npz").exists():
        q, (base, prediction, _) = load("full", ids)
        np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
        p = replay(pool[q], base, prediction, .25, 1e-7)
        freeze(ids[q], pool[q], base, prediction, p, result, version="rank_first_semantic_reconstruction", weight=.25)
    (REPORT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(real["transfer"]["net"], sham["transfer"]["net"], native["net"], result["eligible"], flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ids, y, members, known, later = load_members()
    with threadpool_limits(1):
        for tag in sys.argv[1:]:
            if tag == "report":
                report(ids, y, members.mean(0), known, later)
            else:
                predict(tag, ids, y)
                print(tag, flush=True)
