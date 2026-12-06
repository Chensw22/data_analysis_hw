"""Measure native CPU inference on mixed-type passengers and check query batch invariance."""

import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/flextab_d06"
REPORT = ROOT / "reports/flextab_d06"
os.environ.update(HF_HUB_CACHE=str(OUT / "hub"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  TOKENIZERS_PARALLELISM="false")
sys.path[:0] = [str(OUT / "source"), str(OUT / "runtime"), str(ROOT)]

import numpy as np
import pandas as pd
import torch
from flextab import FlexTabClassifier
from experiments.lightpfn_d02.run import load_manifest


def main():
    protocol = json.loads((REPORT / "source.json").read_text())
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=OUT / "source", text=True).strip()
    assert revision == protocol["code"]["revision"]
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    x, y, groups, ids = load_manifest()
    for col in x.select_dtypes(include="string"):
        x[col] = x[col].astype(object).where(x[col].notna(), np.nan)
    src = ROOT / "artifacts/tabicl_hierarchical_regions_d04/fold4_geometry.npz"
    with np.load(src) as z:
        train, query = z["train"], z["q"]
    idx = np.random.default_rng(61441)
    support, ask = np.sort(idx.choice(train, 96, replace=False)), np.sort(idx.choice(query, 24, replace=False))
    assert not np.intersect1d(groups[support], groups[ask]).size
    assert set(y[support]) == {0, 1} and x.iloc[support].isna().any().any() and x.iloc[ask].isna().any().any()
    start = perf_counter()
    model = FlexTabClassifier(bagging=1, device="cpu", max_context_size=96, sentence_embedder_batch_size=32)
    model.fit(x.iloc[support], pd.Series(y[support], index=x.index[support], name="Transported"))
    np.testing.assert_array_equal(model.classes_, [0, 1])
    p = model.predict_proba(x.iloc[ask], query_chunk_size=8)
    elapsed = perf_counter() - start
    replay = model.predict_proba(x.iloc[ask[::-1]], query_chunk_size=6)[::-1]
    np.testing.assert_allclose(p, replay, rtol=0, atol=1e-4)
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_array_equal(p.argmax(axis=1), replay.argmax(axis=1))
    assert p.shape == (len(ask), 2) and np.isfinite(p).all() and ((p > 0) & (p < 1)).all()
    result = dict(code=revision, implementation="Unmodified SAP CPU classifier, including semantic tokenizer",
                  torch=torch.__version__, pandas=pd.__version__, dtype=str(model.dtype), features=list(x),
                  n_support=len(support), n_query=len(ask), support_ids=ids[support].tolist(),
                  query_ids=ids[ask].tolist(), support_missing_cells=int(x.iloc[support].isna().sum().sum()),
                  query_missing_cells=int(x.iloc[ask].isna().sum().sum()), probabilities=p[:, 1].tolist(),
                  correct=int((p.argmax(axis=1) == y[ask]).sum()), classes=model.classes_.tolist(),
                  max_reordered_batch_difference=float(abs(p - replay).max()), first_seconds=elapsed,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                  hf_hub_offline=os.environ["HF_HUB_OFFLINE"])
    (REPORT / "probe.json").write_text(json.dumps(result, indent=2) + "\n")
    print({key: result[key] for key in ("n_support", "n_query", "correct", "first_seconds",
                                        "max_reordered_batch_difference", "peak_rss_mib")}, flush=True)


if __name__ == "__main__":
    main()
