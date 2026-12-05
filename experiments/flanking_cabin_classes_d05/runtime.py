"""Audit the archived four-view binary probability under the flanking worker's inference batches."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_receipt_auth_d05.worker import predict
from experiments.flanking_cabin_classes_d05.evaluate import OUT
from kaggle_workflow import sha256

if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        for tag in sys.argv[1:]:
            x, y, ids, t, q, s, *_ = inputs(tag)
            orig = OUT.parent / "tabicl_four_view_d03" / f"{tag}_ordinary.npz"
            with np.load(orig) as z:
                np.testing.assert_array_equal(q, z["query"])
                before = z["p"]
            after = predict(x.iloc[s], y[s], x, q)[:, 1]
            dest = OUT / f"{tag}_runtime.npz"
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, ids=ids[q], s=s, q=q, p=after, source=sha256(orig))
            tmp.replace(dest)
            print(
                tag,
                float(np.abs(before - after).max()),
                int(((before >= 0.5) != (after >= 0.5)).sum()),
                flush=True,
            )
