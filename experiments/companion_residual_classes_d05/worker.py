"""Train a classifier with a latent transport subclass determined by its companions' training residuals."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_receipt_auth_d05.worker import predict
from kaggle_workflow import sha256

ART = ROOT / "artifacts"
OUT = ART / "companion_residual_classes_d05"


def encode(ids, y, t, s, teacher, size):
    groups = ids.astype("U4")
    _, idx = np.unique(groups[t], return_inverse=True)
    n = np.bincount(idx)
    np.testing.assert_array_equal(n[idx], size[t])
    r = y[t].astype(float) - teacher
    total = np.bincount(idx, weights=r)
    pos = np.searchsorted(t, s)
    np.testing.assert_array_equal(t[pos], s)
    shock = total[idx[pos]] - r[pos]
    grouped = size[s] > 1
    assert np.all(shock[~grouped] == 0)
    code = (shock > 0).astype(int)
    fake = code.copy()
    rng = np.random.default_rng(600)
    for outcome in (0, 1):
        for tier in (2, 3, 4):
            ix = np.flatnonzero((y[s] == outcome) & (np.minimum(size[s], 4) == tier))
            fake[ix] = code[rng.permutation(ix)]
    baseline = 2 * y[s].astype(int) + grouped
    classes = np.stack([3 * y[s].astype(int) + grouped.astype(int) * (1 + v) for v in (code, fake)])
    np.testing.assert_array_equal(np.bincount(classes[0]), np.bincount(classes[1]))
    return baseline, classes, shock


def run(tag):
    x, y, ids, t, q, s, *_ = inputs(tag)
    size = x.BookingSize.to_numpy(int)
    source = ART / "tabicl_support_prevalence_d04" / f"{tag}_teacher.npz"
    with np.load(source) as z:
        np.testing.assert_array_equal(z["train"], ids[t])
        np.testing.assert_array_equal(z["support"], ids[t])
        base, labels, shock = encode(ids, y, t, s, z["scores"], size)
    dest = OUT / f"{tag}.npz"
    if dest.exists():
        with np.load(dest) as z:
            for key, val in (("s", s), ("q", q), ("ids", ids[q]), ("classes", labels), ("baseline", base)):
                np.testing.assert_array_equal(z[key], val)
            assert z["source"].item() == sha256(source)
        return
    original = predict(x.iloc[s], base, x, q)
    joint = np.stack([predict(x.iloc[s], target, x, q) for target in labels])
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        s=s,
        context=ids[s],
        t=t,
        q=q,
        ids=ids[q],
        size=size[q],
        baseline=base,
        classes=labels,
        shock=shock,
        original=original,
        joint=joint,
        source=sha256(source),
    )
    tmp.replace(dest)
    print(tag, len(q), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        for tag in sys.argv[1:]:
            run(tag)
