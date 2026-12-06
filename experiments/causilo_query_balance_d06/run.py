"""Match unlabeled query covariates with integer multiplicities on fixed regional Causilo supports."""

import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_cluster_context_d02.geometry import manifest_coordinates
from experiments.causilo_joint_4096_d05.run import RELEASE, WEIGHT
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import teacher, get_rows
from kaggle_workflow import sha256

NAME = "causilo_query_balance_d06"
OUT = ROOT / "artifacts" / NAME
REPORT = ROOT / "reports" / NAME
ARMS = ("uniform", "balanced", "shuffled")


def model(cap):
    sys.path.insert(0, str(RELEASE / "packages"))
    from causilo import CausiloClassifier

    return CausiloClassifier(
        checkpoint_path=RELEASE / "model.safetensors",
        device="cpu",
        n_estimators=4,
        random_state=441,
        max_context=cap,
        use_kv_cache=True,
    )


def fit(x, y, s, q, counts, cap):
    clf = model(cap)
    clf.fit(x.iloc[s], y[s], sample_count=counts)
    state = clf._engine.state
    assert not hasattr(state, "members") and len(state.dataset.targets) == len(s)
    assert len(state.dataset.ensemble.feature_signs) == 4
    if counts is not None:
        np.testing.assert_array_equal(state.dataset.frequencies, counts)
    else:
        assert state.dataset.frequencies is None
    p = np.concatenate([clf.predict_proba(x.iloc[q[i : i + 64]])[:, 1] for i in range(0, len(q), 64)])
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()
    return p


def probe(x, y, ids):
    with np.load(ROOT / "artifacts/causilo_four_member_context_d02/fold4_cluster0.npz") as z:
        s = np.sort(np.random.default_rng(62313).choice(z["train"], 64, replace=False))
        q = z["query"][:12]
    rng = np.random.default_rng(62348)
    varying = np.tile([1, 1, 2, 4], 16)
    rng.shuffle(varying)
    out = {}
    for name, c in (("uniform", np.full(64, 2)), ("nonuniform", varying)):
        actual = fit(x, y, s, q, c, 128)
        duplicated = fit(x, y, np.repeat(s, c), q, None, 128)
        dif = float(np.max(abs(actual - duplicated)))
        np.testing.assert_allclose(actual, duplicated, atol=3e-4, rtol=1e-4)
        np.testing.assert_array_equal(actual >= 0.5, duplicated >= 0.5)
        out[name] = dict(effective=int(c.sum()), unique=len(s), query=len(q), maximum_difference=dif)
    out["source_sha256"] = {
        str(f): sha256(RELEASE / "packages/causilo" / f)
        for f in ("estimators.py", "v1_5/execution/fit.py", "v1_5/data/dataset.py")
    }
    out["weight"] = WEIGHT
    (REPORT / "probe.json").write_text(json.dumps(out, indent=2) + "\n")
    print("probe", out, flush=True)


def weights(a, b, y, risk, region):
    n = len(a)
    rng = np.random.default_rng(62310 + region)
    i, j = rng.integers(n, size=(2, 1024))
    bandwidth = np.median(np.linalg.norm(a[i] - a[j], axis=1))
    scale = np.sqrt(np.square(a).sum(1).mean())
    directions = rng.normal(size=(a.shape[1], 64)) / bandwidth

    def features(x):
        phase = x @ directions
        return np.column_stack([x / scale, np.cos(phase) / 8, np.sin(phase) / 8])

    phi, tgt = features(a), features(b).mean(0)
    extra_tgt = 2 * tgt - phi.mean(0)

    def objective(beta):
        logits = phi @ beta
        f = logsumexp(logits) - np.log(n) - extra_tgt @ beta + 0.01 * (beta @ beta)
        g = softmax(logits) @ phi - extra_tgt + 0.02 * beta
        return f, g

    opt = minimize(
        objective,
        np.zeros(phi.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-12, gtol=1e-8, maxiter=250),
    )
    assert opt.success, opt.message
    extra = n * softmax(phi @ opt.x)
    counts = np.floor(extra).astype(int)
    slots = n - int(counts.sum())
    counts[np.argsort(-(extra - counts), kind="stable")[:slots]] += 1
    counts += 1
    cell = 4 * y + np.searchsorted(np.quantile(risk, [0.25, 0.5, 0.75]), risk)
    null = counts.copy()
    rng = np.random.default_rng(62330 + region)
    for key in np.unique(cell):
        ix = np.flatnonzero(cell == key)
        null[ix] = rng.permutation(counts[ix])
    np.testing.assert_array_equal(np.bincount(cell, weights=counts), np.bincount(cell, weights=null))
    np.testing.assert_array_equal(np.sort(counts), np.sort(null))
    all_counts = np.stack([np.full(n, 2), counts, null])
    assert np.all(all_counts >= 1) and np.all(all_counts.sum(1) == 2 * n)
    gaps = np.linalg.norm(all_counts @ phi / (2 * n) - tgt, axis=1)
    return all_counts, gaps


def run(tag, x, y, g, ids):
    t, q = get_rows(tag)
    assert not np.isin(g[q], g[t]).any()
    coords = manifest_coordinates(x, t)
    risk, teachers = teacher(tag, ids, t, q)
    loc = np.full(len(ids), -1, int)
    loc[t] = np.arange(len(t))
    source = ROOT / "artifacts/causilo_joint_4096_d05" / (tag + ".npz")
    with np.load(source) as z:
        for k, v in (("q", q), ("ids", ids[q]), ("t", t), ("labels", y[t]), ("weight", WEIGHT)):
            np.testing.assert_array_equal(z[k], v)
        route = z["route"]
    scores = np.full((3, len(q)), np.nan)
    signatures = []
    for c in range(6):
        old = ROOT / "artifacts/causilo_four_member_context_d02" / f"{tag}_cluster{c}.npz"
        ask = q[route == c]
        with np.load(old) as z:
            s = z["train"]
            np.testing.assert_array_equal(z["query"], ask)
            assert np.isin(s, t).all() and len(np.unique(s)) == len(s) == 2048
        w, gaps = (
            weights(coords[s], coords[ask], y[s], risk[loc[s]], c)
            if len(ask)
            else (np.full((3, len(s)), 2), np.full(3, np.nan))
        )
        signature = dict(
            s=s,
            q=ask,
            ids=ids[ask],
            labels=y[s],
            weight=WEIGHT,
            teacher=teachers,
            ordinary=sha256(old),
            source=sha256(source),
            protocol=sha256(REPORT / "protocol.json"),
        )
        for arm, (name, cnt) in enumerate(zip(ARMS, w, strict=True)):
            dest = OUT / f"{tag}_{c}_{name}.npz"
            if not dest.exists():
                start = perf_counter()
                p = fit(x, y, s, ask, cnt, 4096) if len(ask) else np.empty(0)
                tmp = dest.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp,
                    counts=cnt,
                    p=p,
                    gap=gaps[arm],
                    seconds=perf_counter() - start,
                    rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                    **signature,
                )
                tmp.replace(dest)
            with np.load(dest) as z:
                for k, v in dict(counts=cnt, **signature).items():
                    np.testing.assert_array_equal(z[k], v)
                np.testing.assert_allclose(z["gap"], gaps[arm], atol=1e-8)
                scores[arm, route == c] = z["p"]
            signatures.append(sha256(dest))
        print(tag, c, len(ask), gaps, flush=True)
    assert np.isfinite(scores).all()
    path = OUT / (tag + ".npz")
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        ids=ids[q],
        t=t,
        q=q,
        p=scores,
        route=route,
        inputs=signatures,
        protocol=sha256(REPORT / "protocol.json"),
    )
    tmp.replace(path)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert sha256(RELEASE / "model.safetensors") == WEIGHT
    x, y, g, ids = load_manifest()
    with threadpool_limits(1):
        for tag in sys.argv[1:]:
            if tag == "probe":
                probe(x, y, ids)
            else:
                run(tag, x, y, g, ids)
