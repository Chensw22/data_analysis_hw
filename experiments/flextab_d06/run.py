"""Score a held booking fold with one pass through the pinned FlexTab training context."""

from datetime import datetime, timezone
from hashlib import file_digest
import json
import resource
import subprocess
import sys
from time import perf_counter

from probe import FlexTabClassifier, OUT, REPORT, ROOT, load_manifest, np, pd, torch
from cached import predict


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def run(tag):
    trial = tag == "benchmark"
    fold = "fold4" if trial else tag
    source = ROOT / "artifacts/tabicl_cluster_context_d02" / f"{fold}_ordinary.npz"
    x, y, groups, ids = load_manifest()
    for col in x.select_dtypes(include="string"):
        x[col] = x[col].astype(object).where(x[col].notna(), np.nan)
    with np.load(source) as z:
        s, q = z["support"], z["ask"]
        for name, expected in (("support_labels", y[s]), ("support_ids", ids[s]), ("query_ids", ids[q])):
            np.testing.assert_array_equal(z[name], expected)
    assert len(np.unique(s)) == 2048 and not np.intersect1d(groups[s], groups[q]).size
    if trial:
        rng = np.random.default_rng(61442)
        s = np.sort(rng.choice(s, 192, replace=False))
        q = np.sort(rng.choice(q, 48, replace=False))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=OUT / "source", text=True).strip()
    assert revision == json.loads((REPORT / "source.json").read_text())["code"]["revision"]
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "flextab"], cwd=OUT / "source", check=True)
    signature = dict(source=digest(source), protocol=digest(REPORT / "protocol.json"),
                     weights=digest(REPORT / "source.json"), inference=digest(ROOT / "experiments/flextab_d06/cached.py"))
    dest = OUT / (tag + ".npz")
    summary = REPORT / (tag + ".json")
    if dest.exists() and summary.exists():
        with np.load(dest) as z:
            for key, value in (("s", s), ("q", q), ("ids", ids[q]), ("labels", y[s]), *signature.items()):
                np.testing.assert_array_equal(z[key], value)
        return

    start = perf_counter()
    model = FlexTabClassifier(bagging=1, device="cpu", max_context_size=len(s), sentence_embedder_batch_size=32)
    model.fit(x.iloc[s], pd.Series(y[s], index=x.index[s], name="Transported"))
    np.testing.assert_array_equal(model.classes_, [0, 1])
    loaded = perf_counter()
    prob, embedding = predict(model, x.iloc[q])
    assert embedding.shape == (len(s) + len(q), model.model.config.hidden_size)
    assert np.isfinite(embedding).all()
    if not np.isfinite(prob).all() or prob.shape != (len(q), 2):
        raise ValueError("Invalid FlexTab probability matrix")
    np.testing.assert_allclose(prob.sum(axis=1), 1, atol=1e-6)
    assert ((prob >= 0) & (prob <= 1)).all()
    predicted = perf_counter()
    if trial:
        original = model.predict_proba(x.iloc[q[::-1]], query_chunk_size=24)[::-1]
        difference = float(abs(prob - original).max())
        np.testing.assert_allclose(prob, original, rtol=0, atol=1e-4)
        np.testing.assert_array_equal(prob.argmax(1), original.argmax(1))
    else:
        # The benchmark checks the native full forward. Each real fold checks an independent query
        # subset through the same complete native context, including after all rows were scored together.
        subset = np.unique(np.linspace(len(q) - 1, 0, 8, dtype=int))[::-1]
        original = model.predict_proba(x.iloc[q[subset]], query_chunk_size=8)
        difference = float(abs(prob[subset] - original).max())
        np.testing.assert_allclose(prob[subset], original, rtol=0, atol=2e-4)
        np.testing.assert_array_equal(prob[subset].argmax(1), original.argmax(1))
    stats = dict(tag=tag, rows=len(s), queries=len(q), load_seconds=loaded-start,
                 prediction_seconds=predicted-loaded, native_check_seconds=perf_counter()-predicted,
                 native_difference=difference, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                 completed_at=datetime.now(timezone.utc).isoformat())
    tmp = OUT / (tag + ".tmp.npz")
    np.savez_compressed(tmp, s=s, q=q, labels=y[s], ids=ids[q], p=prob[:,1], embedding=embedding,
                        support_ids=ids[s], **signature)
    tmp.replace(dest)
    summary.write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for tag in sys.argv[1:]:
        run(tag)
