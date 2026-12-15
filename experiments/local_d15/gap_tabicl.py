"""Reconstruct the three TabICL outputs on additional queries of the original folds.

Run .venv-tabpfn/bin/python -Bu -m experiments.local_d15.gap_tabicl from the project root.
"""

import gc
import json
import resource
import time

from experiments.tabicl_hierarchical_regions_d04 import worker as hw
from experiments.tabicl_label_sensitive_distance_d04.run import (
    OUT as SENSITIVE,
    normalized_pcs,
    shuffled_by_booking,
)
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from experiments.local_d15.gap_scope import PREFIX, PROTOCOL, SIZES

OUT = hw.ART / "local_d15" / PROTOCOL
REPORT = hw.ROOT / f"reports/local_d15/{PREFIX}_tabicl.json"
WEIGHT = "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
orig = hw.original
equal = np.testing.assert_array_equal


def peak():
    # The project runs on macOS, where ru_maxrss is in bytes.
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)


def encode(x, anchor, labels, rows, ask):
    model = orig.estimator(1, "repr")
    model.fit(x.iloc[anchor], labels)
    assert model.model_.col_embedder.target_aware and len(model.model_kv_cache_) == 1
    # The anchor rows also go through the query path, before target injection.
    rep = orig.representations(model, x, rows)
    added = orig.representations(model, x, ask)
    del model
    gc.collect()
    return np.vstack([rep, added])


def route(coords, t, q, support, routing):
    train = coords[: len(t)]
    cluster = KMeans(n_clusters=6, n_init=10, random_state=441, algorithm="lloyd").fit(train)
    top = np.argsort(cluster.transform(train).T, axis=1, kind="stable")[:, :2048]
    equal(np.sort(t[top], axis=1), support)
    pred = cluster.predict(coords[len(t) :])
    equal(pred[: len(q)], routing)
    return pred[len(q) :]


def geometry(tag, x, y, ids, t, q, ask, anchor, support, routing, source):
    rows = np.r_[t, q]
    with np.load(hw.OUT / f"{tag}_geometry.npz") as z:
        for k, v in dict(train=t, q=q, anchor=anchor, parent=routing, ids=ids[q]).items():
            equal(z[k], v)
        assert z["native_hash"].item() == WEIGHT and z["source_hash"].item() == source
        old = z["coords"]
    with np.load(SENSITIVE / f"{tag}_geometry.npz") as z:
        equal(z["train"], t)
        equal(z["q"], q)
        equal(z["anchor"], anchor)
        assert z["source"].item() == source
        order = np.argsort(ids[anchor], kind="stable")
        train_ids = ids[anchor][order]
        shuffled = y[anchor].copy()
        shuffled[order], _ = shuffled_by_booking(shuffled[order], train_ids.astype("U4"), train_ids, 441)
        equal(z["labels"][:2], np.stack([y[anchor], shuffled]))
        other, prior, expected = z["supports"][0], z["assignments"][0], z["delta_scales"][0]
    h = encode(x, anchor, y[anchor], rows, ask)
    pca = PCA(n_components=32, svd_solver="randomized", random_state=441).fit(h[: len(t)])
    restored = pca.transform(h[: len(rows)]).astype(float)
    np.testing.assert_allclose(restored, old, rtol=1e-5, atol=1e-4)
    extra = pca.transform(h[len(rows) :]).astype(float)
    base = np.vstack([old, extra])
    first = route(base, t, q, support, routing)
    print(tag, "row assignment", np.bincount(first, minlength=6), peak(), flush=True)
    diff = h - encode(x, anchor, shuffled, rows, ask)
    pcs, scale = normalized_pcs(diff, len(t))
    np.testing.assert_allclose(scale, expected, rtol=1e-5, atol=1e-5)
    base /= np.sqrt(np.mean(np.sum(base[: len(t)] ** 2, axis=1)))
    second = route(np.c_[base, pcs], t, q, other, prior)
    print(tag, "label-sensitive assignment", np.bincount(second, minlength=6), peak(), flush=True)
    audit = dict(
        old_queries=len(q),
        support_sets_verified=12,
        coordinate_max_error=float(abs(restored - old).max()),
        delta_scale_error=float(abs(scale - expected)),
    )
    return extra, (support, routing, first), (other, prior, second), audit


def archived(tag, name, c, ids, y, train, rows):
    if name == "tab":
        src = orig.four.PREVIOUS / f"{tag}_ordinary.npz"
        with np.load(orig.four.OUT / src.name) as z:
            assert z["source_hash"].item() == hw.sha256(src) and z["device"].item() == "cpu"
            equal(z["query"], rows)
            return z["p"]
    if name == "repr_p":
        with np.load(orig.OUT / f"{tag}_cluster{c}.npz") as z:
            equal(z["query"], rows)
            equal(z["support"], train)
            return z["p"]
    assert name == "sensitive"
    with np.load(SENSITIVE / f"{tag}_true{c}.npz") as z:
        equal(z["ids"], ids[rows])
        equal(z["training"], ids[train])
        equal(z["labels"], y[train])
        return z["p"]


def predict(tag, name, plan, x, y, ids, q, ask):
    supports, old, added = plan
    out = np.full(len(ask), np.nan)
    checks = []
    for c in np.unique(added):
        t = supports[c]
        assert len(np.unique(t)) == 2048 and (y[t] >= 0).all()
        rows = q[old == c]
        saved = archived(tag, name, c, ids, y, t, rows)
        probe = np.linspace(0, len(rows) - 1, 8, dtype=int)
        active = added == c
        batch = np.r_[ask[active], rows[probe]]
        model = orig.estimator(4, False)
        model.fit(x.iloc[t], y[t])
        equal(model.classes_, [0, 1])
        p = model.predict_proba(x.iloc[batch])[:, 1].astype(float)
        del model
        gc.collect()
        diff = float(np.max(abs(p[-8:] - saved[probe])))
        print(tag, name, int(c), int(active.sum()), "control error", diff, "peak MiB", peak(), flush=True)
        np.testing.assert_allclose(p[-8:], saved[probe], rtol=0, atol=5e-5)
        equal(p[-8:] >= 0.5, saved[probe] >= 0.5)
        out[active] = p[:-8]
        checks.append(dict(region=int(c), added=int(active.sum()), checked=8, max_error=diff))
    assert np.isfinite(out).all() and ((out >= 0) & (out <= 1)).all()
    return out, checks


def run_fold(k, path):
    start = time.monotonic()
    tag = f"fold{k}"
    x, labels, ids, t, q, anchor, support, routing, source = hw.inputs(tag)
    with np.load(path) as z:
        ask = z["ask"]
        for key, value in dict(ids=ids, g=ids.astype("U4").astype(int), t=t, q=q).items():
            equal(z[key], value)
    assert len(ask) == SIZES[k] and (ask < len(labels)).all() and (ask >= 0).all()
    assert len(np.unique(np.r_[q, ask])) == len(q) + len(ask)
    groups = ids.astype("U4")
    assert not np.intersect1d(groups[t], groups[np.r_[q, ask]]).size
    y = np.full(len(ids), -1, dtype=int)
    y[t] = labels[t]
    del labels
    coords, row, sensitive, audit = geometry(tag, x, y, ids, t, q, ask, anchor, support, routing, source)
    ordinary = (anchor[None, :], np.zeros(len(q), int), np.zeros(len(ask), int))
    outputs = {}
    checks = {}
    for name, plan in (("tab", ordinary), ("repr_p", row), ("sensitive", sensitive)):
        outputs[name], checks[name] = predict(tag, name, plan, x, y, ids, q, ask)
    report = dict(
        plan_sha256=hw.sha256(path),
        training=len(t),
        added=len(ask),
        geometry=audit,
        checks=checks,
        seconds=round(time.monotonic() - start, 3),
        peak_mib=peak(),
    )
    temp = OUT / f"tab{k}.tmp.npz"
    np.savez_compressed(temp, ask=ask, ids=ids[ask], coords=coords, **outputs, report=json.dumps(report))
    with np.load(temp) as z:
        for key, value in dict(ask=ask, ids=ids[ask], coords=coords, **outputs).items():
            equal(z[key], value)
    temp.replace(OUT / f"tab{k}.npz")
    print("Verified", tag, report["seconds"], "seconds", flush=True)


def main():
    plans = [OUT / f"plan{k}.npz" for k in range(len(SIZES))]
    assert all(p.is_file() for p in plans)
    assert hw.sha256(orig.four.WEIGHT) == WEIGHT
    folds = []
    for k, path in enumerate(plans):
        dest = OUT / f"tab{k}.npz"
        if not dest.exists():
            run_fold(k, path)
        with np.load(dest) as z, np.load(path) as v:
            item = json.loads(z["report"].item())
            assert item["plan_sha256"] == hw.sha256(path)
            equal(z["ask"], v["ask"])
            equal(z["ids"], v["ids"][v["ask"]])
            assert z["coords"].shape == (len(v["ask"]), 32)
            folds.append(dict(**item, sha256=hw.sha256(dest)))
    report = dict(
        protocol=PROTOCOL,
        device="cpu",
        weight_sha256=WEIGHT,
        folds=folds,
        seconds=round(sum(r["seconds"] for r in folds), 3),
        peak_mib=max(r["peak_mib"] for r in folds),
        controls="Eight original queries per used support in the same inference batch. All classifications match. No added query labels are used.",
    )
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    hw.torch.set_num_threads(1)
    hw.torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        main()
