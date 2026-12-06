"""Evaluate linear and quadratic class densities on cached FlexTab encoder row tokens."""

import argparse
from pathlib import Path
import json
import sys

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import expit
from sklearn.covariance import oas
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_graph_variation_d05.export_tied_mean import MEMBERS, load_members
from experiments.causilo_full_control_d03.run import comparison
from experiments.new_foundation_models_d05.run import design
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

SOURCE = ROOT / "artifacts/flextab_d06"
PARENT = ROOT / "reports/flextab_d06"
REPORT = ROOT / "reports/flextab_semantic_density_d06"
SPLIT_SEED = 260612
RECIPES = ("transfer", "mixture")


def inputs(tag, ids, y):
    trial = tag == "benchmark"
    _, q, s, source = design("fold4" if trial else tag, ids, y)
    if trial:
        rng = np.random.default_rng(61442)
        s = np.sort(rng.choice(s, 192, replace=False))
        q = np.sort(rng.choice(q, 48, replace=False))
    with np.load(SOURCE / f"{tag}.npz") as z:
        expected = dict(s=s, q=q, ids=ids[q], support_ids=ids[s], labels=y[s], source=sha256(source),
                        weights=sha256(PARENT / "source.json"), protocol=sha256(PARENT / "protocol.json"),
                        inference=sha256(ROOT / "experiments/flextab_d06/cached.py"))
        for key, value in expected.items():
            np.testing.assert_array_equal(z[key], value)
        embedding = z["embedding"]
        assert embedding.shape == (len(s) + len(q), 768) and embedding.dtype == np.float16
        assert np.isfinite(embedding).all()
        native = z["p"]
        assert native.shape == (len(q),) and np.isfinite(native).all() and ((0 <= native) & (native <= 1)).all()
    return s, q, embedding.astype(np.float64), native


def gaussian_score(points, mean, covariance):
    lower = cholesky(covariance, lower=True)
    u = solve_triangular(lower, (points - mean).T, lower=True)
    return -.5 * np.einsum("ij,ij->j", u, u) - np.log(np.diag(lower)).sum()


def discriminants(support, y, evaluate, verify=False):
    pca = PCA(n_components=32, svd_solver="full")
    z = pca.fit_transform(support)
    query = pca.transform(evaluate)
    means = np.stack([z[y == label].mean(0) for label in (0, 1)])
    residual = z - means[y.astype(int)]
    pooled, shared_shrink = oas(residual, assume_centered=True)
    lda = np.zeros(len(query))
    qda = np.zeros_like(lda)
    shrink = []
    independent_scores = []
    for label, sign in ((0, -1), (1, 1)):
        specific, weight = oas(residual[y == label], assume_centered=True)
        prior = np.log(np.mean(y == label))
        lda += sign * (gaussian_score(query, means[label], pooled) + prior)
        qda += sign * (gaussian_score(query, means[label], specific) + prior)
        shrink.append(float(weight))
        if verify:
            from scipy.stats import multivariate_normal

            points = query[np.linspace(0, len(query) - 1, 9, dtype=int)]
            independent_scores.append(np.stack([multivariate_normal.logpdf(points, means[label], cov) + prior
                                                for cov in (pooled, specific)]))
    if verify:
        ix = np.linspace(0, len(query) - 1, 9, dtype=int)
        np.testing.assert_allclose(np.stack([lda[ix], qda[ix]]), independent_scores[1] - independent_scores[0],
                                   rtol=1e-10, atol=1e-10)
    return lda, qda - lda, dict(pca_explained=float(pca.explained_variance_ratio_.sum()),
                                shared_shrinkage=float(shared_shrink), class_shrinkage=shrink)


def calibrated(lda, quadratic_delta, y, seed):
    n = len(y)
    normalized = (lda - lda[:n].mean()) / max(lda[:n].std(), 1e-10)
    basis = np.column_stack((np.ones(len(lda)), normalized))
    projection = np.linalg.lstsq(basis[:n], quadratic_delta[:n], rcond=None)[0]
    innovation = quadratic_delta - basis @ projection
    innovation /= max(innovation[:n].std(), 1e-10)
    permutation = np.arange(n)
    rng = np.random.default_rng(seed)
    for cell in np.array_split(np.argsort(lda[:n], kind="stable"), 8):
        permutation[cell] = rng.permutation(cell)
    np.testing.assert_array_equal(np.sort(permutation), np.arange(n))
    plain = normalized[:, None]
    actual = np.column_stack((normalized, innovation))
    shuffled = actual[:n].copy()
    shuffled[:, 1] = shuffled[permutation, 1]
    scores = []
    for fit_x, predict_x in ((plain[:n], plain[n:]), (actual[:n], actual[n:]), (shuffled, actual[n:])):
        clf = LogisticRegression(C=1 / 8, solver="lbfgs", tol=1e-9, max_iter=250)
        clf.fit(fit_x, y)
        assert clf.n_iter_.max() < 250
        scores.append(expit(clf.decision_function(predict_x)))
    return np.stack(scores)


def forecasts(tag, ids, y, center):
    s, q, embedding, native = inputs(tag, ids, y)
    train, ask = embedding[:len(s)], embedding[len(s):]
    groups = ids[s].astype("U4")
    splitter = GroupKFold(3, shuffle=True, random_state=SPLIT_SEED)
    fits, pieces, calibrations = [], [], []
    for i, (bank, calibration) in enumerate(splitter.split(train, groups=groups)):
        assert not np.intersect1d(groups[bank], groups[calibration]).size
        evaluate = np.vstack((train[calibration], ask))
        lda, delta, stats = discriminants(train[bank], y[s[bank]], evaluate, verify=tag == "benchmark")
        pieces.append(calibrated(lda, delta, y[s[calibration]], SPLIT_SEED + i + 1))
        stats.update(density_rows=len(bank), calibration_rows=len(calibration))
        fits.append(stats)
        calibrations.append(calibration)
    np.testing.assert_array_equal(np.sort(np.concatenate(calibrations)), np.arange(len(s)))
    lda, qda, sham = np.mean(pieces, axis=0)
    scores = dict(lda=lda, quadratic=qda, shuffle=sham, native_flextab=native,
                  transfer=replay(center[q], lda, qda, .25, 1e-7),
                  transfer_shuffle=replay(center[q], lda, sham, .25, 1e-7),
                  mixture=.8 * center[q] + .2 * qda, mixture_shuffle=.8 * center[q] + .2 * sham,
                  mixture_lda=.8 * center[q] + .2 * lda, mixture_native=.8 * center[q] + .2 * native)
    assert all(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all() for p in scores.values())
    return q, scores, fits


def measure(y, center, scores):
    metrics = {name: comparison(y, center, p) for name, p in scores.items()}
    metrics["quadratic_vs_lda"] = comparison(y, scores["lda"], scores["quadratic"])
    metrics["quadratic_vs_flextab"] = comparison(y, scores["native_flextab"], scores["quadratic"])
    metrics["quadratic_vs_shuffle"] = comparison(y, scores["shuffle"], scores["quadratic"])
    center_good = (center >= .5) == y
    native_good = (scores["native_flextab"] >= .5) == y
    linear_good = (scores["lda"] >= .5) == y
    quadratic_good = (scores["quadratic"] >= .5) == y
    metrics["unanimous_before_quadratic"] = dict(
        center_and_native_wrong=int((~center_good & ~native_good).sum()),
        quadratic_right_among_both_wrong=int((~center_good & ~native_good & quadratic_good).sum()),
        quadratic_wrong_among_both_right=int((center_good & native_good & ~quadratic_good).sum()),
        center_native_linear_wrong=int((~center_good & ~native_good & ~linear_good).sum()),
        quadratic_right_among_three_wrong=int((~center_good & ~native_good & ~linear_good & quadratic_good).sum()),
        quadratic_wrong_among_three_right=int((center_good & native_good & linear_good & ~quadratic_good).sum()),
    )
    return metrics


def write(name, data):
    tmp = REPORT / f"{name}.tmp.json"
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(REPORT / f"{name}.json")


def main(mode):
    ids, y, members, known, later = load_members()
    center = members.mean(0)
    protocol = sha256(REPORT / "protocol.json")
    if mode == "full":
        study = json.loads((REPORT / "results.json").read_text())
        assert study["protocol"] == protocol
        if not study["eligible"]:
            return
        q, scores, _ = forecasts("full", ids, y, center)
        np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
        dest = REPORT / "full_probabilities.npz"
        np.savez_compressed(dest, ids=ids[q], parent=center[q], lda=scores["lda"], quadratic=scores["quadratic"],
                            **{name: scores[name] for name in study["eligible"]})
        with np.load(dest) as saved:
            np.testing.assert_array_equal(saved["ids"], ids[q])
            reconstructed = dict(transfer=replay(saved["parent"], saved["lda"], saved["quadratic"], .25, 1e-7),
                                 mixture=.8 * saved["parent"] + .2 * saved["quadratic"])
            for name in study["eligible"]:
                np.testing.assert_array_equal(reconstructed[name], saved[name])
        return
    tags = [mode] if mode != "ready" else [f"fold{k}" for k in range(5) if (SOURCE / f"fold{k}.npz").is_file()]
    pooled, rows = {}, []
    for tag in tags:
        q, scores, fits = forecasts(tag, ids, y, center)
        stats = measure(y[q], center[q], scores)
        fold_report = dict(tag=tag, source=sha256(SOURCE / f"{tag}.npz"), protocol=protocol,
                           metrics=stats, calibration=fits)
        if tag == "benchmark":
            folder = SOURCE / "source/flextab"
            fold_report["verified"] = dict(
                support_rows=192, query_rows=48,
                independent_check="Both Gaussian log posterior odds matched scipy.stats.multivariate_normal "
                                  "on nine dispersed evaluation rows in each of three density fits.",
                implementation="SAP FlexTab apply_embeddings slices off the final target column before "
                               "forward_encoder. The embedding layer injects target values into that last column "
                               "and normalizes only the hidden axis. The separate decoder consumes this target "
                               "column after row-token projection. Single bag with no context truncation "
                               "preserves the original support order. The tokenizer concatenates support then query.",
                archive_inference=sha256(ROOT / "experiments/flextab_d06/cached.py"),
                original_source={path: sha256(folder / path) for path in
                                 ("model/embeddings.py", "model/torch_model.py", "data/tokenizer.py", "flextab.py")},
            )
        write(tag, fold_report)
        for name, p in scores.items():
            pooled.setdefault(name, []).append(p)
        rows.append(q)
        print(tag, [(k, stats[k]["net"]) for k in ("quadratic_vs_lda", *RECIPES)], flush=True)
    if mode == "ready" and len(tags) == 5:
        rows = np.concatenate(rows)
        np.testing.assert_array_equal(np.sort(rows), np.flatnonzero(known))
        pooled = {k: np.concatenate(parts) for k, parts in pooled.items()}
        overall = measure(y[rows], center[rows], pooled)
        mask = later[rows]
        tail = measure(y[rows][mask], center[rows][mask], {k: v[mask] for k, v in pooled.items()})
        relative = overall["quadratic_vs_lda"]
        native_ok = relative["net"] > 0 or relative["after_log_loss"] < relative["before_log_loss"]
        eligible = [name for name in RECIPES if native_ok and tail[name]["net"] >= 0 and
                    overall[name]["net"] > max(0, overall[name + "_shuffle"]["net"])]
        write("results", dict(protocol=protocol, references=MEMBERS, folds={tag: sha256(REPORT / f"{tag}.json")
                             for tag in tags}, overall=overall, later=tail, eligible=eligible))
        print("all", {k: overall[k]["net"] for k in (*RECIPES, "quadratic_vs_lda")}, eligible, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["benchmark", "ready", "full", *(f"fold{i}" for i in range(5))])
    with threadpool_limits(1):
        main(parser.parse_args().mode)
