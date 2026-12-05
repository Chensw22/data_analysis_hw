"""Provide out-of-bank graph residual estimates as inputs to two native foundation classifiers."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from experiments.booking_graph_variation_d05.run import graph, curvature, solve, WIDTHS, odds
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.independent_booking_partition_d05.assess import assess
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "native_graph_context_d05"
REPORT = ROOT / "reports" / OUT.name
METHODS = ("both_native", "causilo", "tabicl")
RELEASE = ART / "causilo_d02"
WEIGHT_HASHES = (
    "b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2",
    "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0",
)


def plan(tag, ids):
    t, q = get_rows(tag)
    src = (
        ART / "independent_booking_partition_d05" / f"fold{tag[3:]}.npz"
        if tag.startswith("alt")
        else ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz"
    )
    with np.load(src) as z:
        s = z["anchor"]
        np.testing.assert_array_equal(z["ids"], ids[q])
    group = ids.astype("U4")
    d = t[~np.isin(group[t], group[s])]
    assert (
        np.isin(s, t).all()
        and not np.isin(group[d], group[np.r_[s, q]]).any()
        and not np.isin(group[s], group[q]).any()
    )
    return t, q, s, d, sha256(src)


def graph_inputs(x, y, g, d, s, q):
    from experiments.independent_booking_partition_d05.worker import folds, representations, estimator
    from experiments.catboost_single_missing_d03.run import fit, CATEGORIES

    ix = np.r_[d, s, q]
    hold = np.r_[s, q]
    n = len(d)
    context = np.sort(train_test_split(d, train_size=1536, random_state=215, stratify=y[d])[0])
    encoder = estimator(1, "repr")
    encoder.fit(x.iloc[context], y[context])
    emb = representations(encoder, x, ix)
    spot = np.linspace(0, len(ix) - 1, 19, dtype=int)
    np.testing.assert_allclose(representations(encoder, x, ix[spot]), emb[spot], rtol=2e-4, atol=3e-4)
    coords = PCA(n_components=32, svd_solver="randomized", random_state=441).fit(emb[:n]).transform(emb)
    del encoder, emb
    frame = x.copy()
    for col in CATEGORIES:
        frame[col] = frame[col].fillna("__MISSING__").astype(str)
    inner = folds(y[d], g[d], 3, 344)
    p = np.empty(len(ix))
    for k in range(3):
        take = inner == k
        p[np.flatnonzero(take)] = fit(frame, y, d[~take]).predict_proba(frame.iloc[d[take]])[:, 1]
    p[n:] = fit(frame, y, d).predict_proba(frame.iloc[hold])[:, 1]
    eta = odds(p)
    train = np.arange(n)
    _, iv, ct = np.unique(g[d], return_inverse=True, return_counts=True)
    labels = np.column_stack([y[d], 1 / ct[iv]])
    l, r, w = graph(coords, g[ix])
    quad = solve(eta, labels, train, l, r, w)
    results = [[quad[n:]]]
    membership = np.repeat([0, 1, 2], [len(d), len(s), len(q)])

    def tier(v):
        return np.digitize(v, np.quantile(v, [0.25, 0.5, 0.75]))

    cell = (
        tier(w)
        + 4 * tier(abs(eta[l] - eta[r]))
        + 16 * (np.maximum(membership[l], membership[r]) * 3 + np.minimum(membership[l], membership[r]))
    )
    rng = np.random.default_rng(4415)
    perm = np.arange(len(w))
    for c in np.unique(cell):
        use = np.flatnonzero(cell == c)
        perm[use] = rng.permutation(use)
    np.testing.assert_array_equal(cell, cell[perm])
    actual = []
    shuffled = []
    for width in WIDTHS:
        robust = solve(eta, labels, train, l, r, w, width, quad)
        multiplier = curvature(robust[l] - robust[r], width)
        null = solve(eta, labels, train, l, r, w * multiplier[perm], start=quad)
        actual.append(robust[n:])
        shuffled.append(null[n:])
    results.extend([actual, shuffled])
    return p[n:], np.stack([np.mean(v, axis=0) for v in results]), context, inner


def causilo(x, y, s, q):
    sys.path.insert(0, str(RELEASE / "packages"))
    from causilo import CausiloClassifier

    model = CausiloClassifier(
        checkpoint_path=RELEASE / "model.safetensors",
        device="cpu",
        random_state=441,
        n_estimators=4,
        max_context=2048,
        use_kv_cache=True,
    )
    model.fit(x.iloc[s], y[s])
    np.testing.assert_array_equal(model.classes_, [0, 1])
    return np.concatenate(
        [model.predict_proba(x.iloc[v])[:, 1] for v in np.array_split(q, (len(q) + 63) // 64)]
    )


def run(tag, x, y, g, ids, hashes):
    from experiments.independent_booking_partition_d05.worker import predict

    t, q, s, d, source = plan(tag, ids)
    if (OUT / f"{tag}.npz").exists():
        read(tag, ids, y, t, q)
        return
    p, offset, context, inner = graph_inputs(x, y, g, d, s, q)
    rows = np.r_[s, q]
    frame = x.iloc[rows].copy().reset_index(drop=True)
    frame["OutsideTreeProbability"] = p
    train = np.arange(len(s))
    query = np.arange(len(s), len(rows))
    out = []
    for correction in offset:
        frame["OutsideGraphResidual"] = correction
        out.append([causilo(frame, y[s], train, query), predict(frame, y[s], train, query)])
    tmp = OUT / f"{tag}.tmp.npz"
    np.savez_compressed(
        tmp,
        ids=ids[q],
        labels=y[t],
        q=q,
        t=t,
        s=s,
        d=d,
        context=context,
        inner=inner,
        source=source,
        support_labels=y[s],
        ck=hashes,
        protocol=sha256(REPORT / "protocol.json"),
        teacher=p,
        offset=offset,
        p=out,
    )
    tmp.replace(OUT / f"{tag}.npz")
    print(tag, len(d), len(q), flush=True)


def read(tag, ids, y, t, q):
    a, b, s, d, src = plan(tag, ids)
    g = ids.astype("U4")
    np.testing.assert_array_equal(t, a)
    np.testing.assert_array_equal(q, b)
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("s", s),
            ("d", d),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("support_labels", y[s]),
            ("source", src),
        ):
            np.testing.assert_array_equal(z[k], v)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json") and np.isin(z["context"], d).all()
        assert len(np.unique(z["context"])) == 1536
        for k in range(3):
            assert not np.isin(g[d[z["inner"] == k]], g[d[z["inner"] != k]]).any()
        np.testing.assert_array_equal(z["ck"], WEIGHT_HASHES)
        p = z["p"].swapaxes(0, 1)
        assert np.isfinite(z["offset"]).all()
    assert p.shape == (2, 3, len(q)) and ((p > 0) & (p < 1)).all()
    v = np.concatenate([expit(odds(p).mean(0))[None], p])
    return v[:, 0], v[:, 1:]


if __name__ == "__main__":
    import torch
    from experiments.independent_booking_partition_d05.worker import four

    OUT.mkdir(exist_ok=True)
    x, y, g, ids = four.load_manifest()
    for c in x.select_dtypes(include=["object", "string"]):
        x[c] = x[c].astype(object).where(x[c].notna(), np.nan)
    _, labels, *_ = load_booking_conformity()
    np.testing.assert_array_equal(y, labels)
    hashes = [sha256(RELEASE / "model.safetensors"), sha256(four.WEIGHT)]
    np.testing.assert_array_equal(hashes, WEIGHT_HASHES)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        for tag in sys.argv[1:]:
            if tag == "report":
                assess(OUT, REPORT, read, METHODS, "rank_first_native_graph_context")
            else:
                run(tag, x, y, g, ids, hashes)
