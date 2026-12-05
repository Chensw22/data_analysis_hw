"""Split each observed outcome into equally common, teacher-defined easy and hard examples."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_row_representation_d03.run import estimator
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/risk_subclasses_d05"


def context(x, y, ids, q, s, teacher, source, path):
    margin = (2 * y[s].astype(int) - 1) * logit(teacher.clip(1e-7, 1 - 1e-7))
    thresholds = [np.median(margin[y[s] == k]) for k in (0, 1)]
    hard = margin < np.asarray(thresholds)[y[s].astype(int)]
    fake = hard.copy()
    rng = np.random.default_rng(441)
    for k in (0, 1):
        sel = np.flatnonzero(y[s] == k)
        fake[sel] = hard[rng.permutation(sel)]
    labels = np.stack([2 * y[s].astype(int) + v for v in (hard, fake)])
    np.testing.assert_array_equal(np.bincount(labels[0]), np.bincount(labels[1]))
    if not path.exists():
        rows = []
        for enc in labels:
            model = estimator(4, False)
            model.fit(x.iloc[s], enc)
            np.testing.assert_array_equal(model.classes_, np.arange(4))
            parts = [model.predict_proba(x.iloc[q[i : i + 512]]) for i in range(0, len(q), 512)]
            row = np.concatenate(parts).astype(float) if parts else np.empty((0, 4))
            np.testing.assert_allclose(row.sum(1), 1, atol=1e-5)
            rows.append(row)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            joint=rows,
            labels=labels,
            s=s,
            train=ids[s],
            q=q,
            ids=ids[q],
            thresholds=thresholds,
            source=sha256(source),
        )
        tmp.replace(path)
    with np.load(path) as z:
        for key, expected in (("labels", labels), ("train", ids[s]), ("q", q), ("ids", ids[q])):
            np.testing.assert_array_equal(z[key], expected)
    print(path.stem, flush=True)


def fit(tag, regional=False):
    x, y, ids, t, q, s, *_ = inputs(tag)
    source = ROOT / "artifacts/tabicl_support_prevalence_d04" / f"{tag}_teacher.npz"
    with np.load(source) as z:
        np.testing.assert_array_equal(z["support"], ids[t])
        teacher = z["scores"]
    if regional:
        dest = ROOT / "artifacts/regional_difficulty_d05"
        dest.mkdir(exist_ok=True)
        with np.load(ROOT / "artifacts/tabicl_label_sensitive_distance_d04" / f"{tag}_geometry.npz") as z:
            np.testing.assert_array_equal(z["train"], t)
            np.testing.assert_array_equal(z["q"], q)
            plans = [
                (support, q[z["assignments"][0] == c], dest / f"{tag}_region{c}.npz")
                for c, support in enumerate(z["supports"][0])
            ]
    else:
        plans = [(s, q, OUT / f"{tag}_balanced.npz")]
    for support, query, path in plans:
        positions = np.searchsorted(t, support)
        np.testing.assert_array_equal(t[positions], support)
        context(x, y, ids, query, support, teacher[positions], source, path)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        for tag in (v for v in sys.argv[1:] if v != "--regional"):
            fit(tag, "--regional" in sys.argv)
