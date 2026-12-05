"""Refit an ordinary and regional foundation model and a tree reference on new booking splits."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from threadpoolctl import threadpool_limits
from experiments.tabicl_row_representation_d03.run import estimator, representations, four
from experiments.catboost_single_missing_d03.run import CATEGORIES, fit
from kaggle_workflow import sha256
from scored_context_incumbent import ART

OUT = ART / "independent_booking_partition_d05"
REPORT = ROOT / "reports" / OUT.name
SEED = 20261205


def folds(y, groups, number, seed):
    assignment = np.full(len(y), -1, int)
    for k, (t, q) in enumerate(
        StratifiedGroupKFold(n_splits=number, shuffle=True, random_state=seed).split(y, y, groups)
    ):
        assert not np.intersect1d(groups[t], groups[q]).size
        assignment[q] = k
    assert (assignment >= 0).all()
    return assignment


def predict(x, y, s, q):
    clf = estimator(4, False)
    clf.fit(x.iloc[s], y[s])
    np.testing.assert_array_equal(clf.classes_, [0, 1])
    return np.concatenate([clf.predict_proba(x.iloc[q[j : j + 512]])[:, 1] for j in range(0, len(q), 512)])


def run(k, x, y, g, ids, partition, weight):
    t = np.flatnonzero(partition != k)
    q = np.flatnonzero(partition == k)
    dest = OUT / f"fold{k}.npz"
    proto = sha256(REPORT / "protocol.json")
    if dest.exists():
        with np.load(dest) as f:
            np.testing.assert_array_equal(f["q"], q)
            np.testing.assert_array_equal(f["labels"], y[t])
            assert f["protocol"].item() == proto and f["weight"].item() == weight
        return
    s = np.sort(train_test_split(t, train_size=2048, random_state=441, stratify=y[t])[0])
    encoder = estimator(1, "repr")
    encoder.fit(x.iloc[s], y[s])
    rows = np.r_[t, q]
    emb = representations(encoder, x, rows)
    check = np.linspace(0, len(rows) - 1, 17, dtype=int)
    np.testing.assert_allclose(representations(encoder, x, rows[check]), emb[check], rtol=1e-4, atol=3e-4)
    del encoder
    pca = PCA(n_components=32, svd_solver="randomized", random_state=441).fit(emb[: len(t)])
    z = pca.transform(emb).astype(float)
    del emb
    train = z[: len(t)]
    cluster = KMeans(n_clusters=6, n_init=10, random_state=441, algorithm="lloyd").fit(train)
    distance = cluster.transform(train)
    route = cluster.predict(z[len(t) :])
    supports = np.stack([np.sort(t[np.argsort(d, kind="stable")[:2048]]) for d in distance.T])
    ordinary = predict(x, y, s, q)
    regional = np.full(len(q), np.nan)
    for c, subset in enumerate(supports):
        mask = route == c
        if mask.any():
            regional[mask] = predict(x, y, subset, q[mask])
    table = x.copy()
    for name in CATEGORIES:
        table[name] = table[name].fillna("__MISSING__").astype(str)
    tree = fit(table, y, t).predict_proba(table.iloc[q])[:, 1]
    inside = folds(y[t], g[t], 3, 501)
    train_p = np.full(len(t), np.nan)
    for role in range(3):
        mask = inside == role
        train_p[mask] = fit(table, y, t[~mask]).predict_proba(table.iloc[t[mask]])[:, 1]
    assert np.isfinite(np.r_[ordinary, regional, tree, train_p]).all()
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        anchor=s,
        anchor_labels=y[s],
        coordinates=z,
        route=route,
        regional_support=supports,
        ordinary=ordinary,
        regional=regional,
        tree=tree,
        inner=inside,
        train_p=train_p,
        variance=pca.explained_variance_ratio_.sum(),
        protocol=proto,
        weight=weight,
    )
    tmp.replace(dest)
    print("fold", k, len(t), len(q), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    x, y, g, ids = four.load_manifest()
    for c in x.select_dtypes(include=["object", "string"]):
        x[c] = x[c].astype(object).where(x[c].notna(), np.nan)
    part = folds(y, g[: len(y)], 5, SEED)
    weight = sha256(four.WEIGHT)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        for k in sys.argv[1:]:
            run(int(k), x, y, g, ids, part, weight)
