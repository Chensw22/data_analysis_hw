"""Evaluate equal supervised tree models with genuine and matched shuffled encoder features."""

from pathlib import Path
import json
import resource
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.catboost_single_missing_d03.run import CATEGORIES, SETTINGS, load_manifest
from experiments.crossfit_name_effect_d05.run import scores
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/flextab_full_readout_d06"
REPORT = ROOT / "reports/flextab_full_readout_d06"
SCOPES = ("support", "all_training")
ARMS = ("raw", "semantic", "shuffled")
PCA_COLS = [f"FlexTabPC{i + 1:02}" for i in range(32)]


def saved(tag):
    return OUT / f"{tag}_predictions.npz"


def load_rows(tag, ids, y):
    geometry = "fold4" if tag == "benchmark" else tag
    t, q = get_rows(geometry)
    risk, teacher_hashes = scores(geometry, ids, t, q)
    risk_aligned = np.full(len(ids), np.nan)
    risk_aligned[np.r_[t, q]] = risk
    core = ROOT / "artifacts/flextab_d06" / (tag + ".npz")
    if tag == "full" and not core.is_file():
        core = OUT / tag / "core.npz"
    encoder_report = REPORT / f"{tag}_encoder.json"
    manifest = json.loads(encoder_report.read_text())
    assert sha256(core) == manifest["core_sha256"]
    with np.load(core) as z:
        s, kept, emb = z["s"], z["q"], z["embedding"]
        np.testing.assert_array_equal(ids[s], z["support_ids"])
        np.testing.assert_array_equal(ids[kept], z["ids"])
        np.testing.assert_array_equal(y[s], z["labels"])
    if tag == "benchmark":
        assert np.isin(kept, q).all()
        q = kept
        with np.load(OUT / tag / "block0.npz") as z:
            small = np.r_[s, z["r"]]
            assert np.isin(small, t).all()
            t = np.sort(small)
    else:
        np.testing.assert_array_equal(q, kept)
    assert emb.shape == (len(s) + len(q), 768)
    train_pos = np.full(len(ids), -1, int)
    train_pos[t] = np.arange(len(t))
    filled = np.zeros(len(t), bool)
    features = np.empty((len(t), 768), np.float32)

    def insert(rows, values):
        pos = train_pos[rows]
        assert (pos >= 0).all() and len(pos) == len(np.unique(pos)) and not filled[pos].any()
        assert values.shape == (len(pos), 768) and np.isfinite(values).all()
        features[pos] = values
        filled[pos] = True

    insert(s, emb[: len(s)])
    for name, expected in manifest["hashes"].items():
        path = OUT / tag / name
        assert sha256(path) == expected
        with np.load(path) as z:
            rows = z["r"]
            np.testing.assert_array_equal(ids[rows], z["ids"])
            insert(rows, z["embedding"])
    assert filled.all() and np.isfinite(emb[len(s) :]).all()
    return t, q, s, features, emb[len(s) :].astype(np.float32), train_pos[s], risk_aligned, teacher_hashes


def stratified_permutation(raw, rows, risk, edges, seed):
    group = pd.MultiIndex.from_arrays(
        [
            raw.HomePlanet.iloc[rows],
            raw.CryoSleep.iloc[rows],
            np.searchsorted(edges, risk[rows], side="right"),
        ]
    )
    codes, _ = pd.factorize(group)
    order = np.arange(len(rows))
    rng = np.random.default_rng(seed)
    for key in np.unique(codes):
        which = np.flatnonzero(codes == key)
        order[which] = rng.permutation(which)
    np.testing.assert_array_equal(codes, codes[order])
    np.testing.assert_array_equal(np.sort(order), np.arange(len(rows)))
    return order


def add_features(x, z):
    return pd.concat([x, pd.DataFrame(z, index=x.index, columns=PCA_COLS)], axis=1)


def fit_model(xt, y, xq, dest=None):
    model = CatBoostClassifier(**{**SETTINGS, "thread_count": 1})
    model.fit(xt, y, cat_features=[c for c in xt if c in CATEGORIES])
    p = model.predict_proba(xq, thread_count=1)[:, 1]
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()
    if dest:
        tmp = dest.with_suffix(".tmp.cbm")
        model.save_model(str(tmp))
        tmp.replace(dest)
        restored = CatBoostClassifier().load_model(str(dest)).predict_proba(xq, thread_count=1)[:, 1]
        np.testing.assert_array_equal(p, restored)
    return p


def run(tag):
    start = perf_counter()
    raw, y, group, ids = load_manifest()
    assert raw.shape == (len(ids), 15)
    for c in CATEGORIES:
        raw[c] = raw[c].fillna("__MISSING__").astype(str)
    t, q, s, et, eq, spos, risk, teacher = load_rows(tag, ids, y)
    assert not np.intersect1d(group[t], group[q]).size
    assert np.isfinite(risk[np.r_[t, q]]).all()
    signature = dict(
        protocol=sha256(REPORT / "protocol.json"),
        encoder=sha256(REPORT / f"{tag}_encoder.json"),
        readout=sha256(Path(__file__)),
        teachers=teacher,
    )
    dest = saved(tag)
    meta = REPORT / f"{tag}_readout.json"
    if dest.exists() and meta.exists():
        with np.load(dest) as z:
            for name, val in dict(t=t, q=q, s=s, ids=ids[q], **signature).items():
                np.testing.assert_array_equal(z[name], val)
        assert sha256(dest) == json.loads(meta.read_text())["sha256"]
        return
    results, diagnostic = [], {}
    for which, loc in zip(SCOPES, (spos, np.arange(len(t))), strict=True):
        used = t[loc]
        pca = PCA(n_components=len(PCA_COLS), svd_solver="randomized", random_state=441)
        pca.fit(et[loc])
        zt, zq = pca.transform(et[loc]), pca.transform(eq)
        edges = np.quantile(risk[used], [0.2, 0.4, 0.6, 0.8])
        train_order = stratified_permutation(raw, used, risk, edges, 61651)
        query_order = stratified_permutation(raw, q, risk, edges, 61652)
        xt, xq = raw.iloc[used], raw.iloc[q]
        save_models = tag in ("full", "benchmark") and which == "all_training"
        outputs = []
        for name, extra in zip(ARMS, (None, (zt, zq), (zt[train_order], zq[query_order])), strict=True):
            a, b = (xt, xq) if extra is None else (add_features(xt, extra[0]), add_features(xq, extra[1]))
            model_path = OUT / tag / (name + ".cbm") if save_models else None
            outputs.append(fit_model(a, y[used], b, model_path))
        results.append(outputs)
        diagnostic[which] = dict(
            training_rows=len(used),
            explained_variance=float(pca.explained_variance_ratio_.sum()),
            train_shuffled=int((train_order != np.arange(len(used))).sum()),
            query_shuffled=int((query_order != np.arange(len(q))).sum()),
        )
        if save_models:
            path = OUT / tag / "pca.npz"
            np.savez_compressed(path, mean=pca.mean_, components=pca.components_, query_order=query_order)
            with np.load(path) as z:
                projected = eq @ z["components"].T
                projected -= z["mean"].reshape(1, -1) @ z["components"].T
                np.testing.assert_allclose(projected, zq, rtol=2e-5, atol=2e-5)
                inputs = (xq, add_features(xq, projected), add_features(xq, projected[z["query_order"]]))
            for arm, query_frame, expected in zip(ARMS, inputs, outputs, strict=True):
                restored = CatBoostClassifier().load_model(str(OUT / tag / (arm + ".cbm")))
                np.testing.assert_array_equal(
                    restored.predict_proba(query_frame, thread_count=1)[:, 1], expected
                )
            diagnostic[which]["full_model_sha256"] = {
                p.name: sha256(p) for p in [path, *[(OUT / tag / (name + ".cbm")) for name in ARMS]]
            }
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, t=t, q=q, s=s, ids=ids[q], support_labels=y[s], p=results, scopes=SCOPES, arms=ARMS, **signature
    )
    tmp.replace(dest)
    diagnostic.update(
        sha256=sha256(dest),
        seconds=perf_counter() - start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    )
    meta.write_text(json.dumps(diagnostic, indent=2) + "\n")
    print(tag, diagnostic, flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        for arg in sys.argv[1:]:
            run(arg)
