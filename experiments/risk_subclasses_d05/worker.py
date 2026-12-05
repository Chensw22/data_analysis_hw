"""Fit the two four-class TabICL contexts in the native model environment."""

from pathlib import Path
import sys

import torch
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/risk_subclasses_d05"


def worker(tag):
    from experiments.tabicl_hierarchical_regions_d04.worker import inputs
    from experiments.tabicl_row_representation_d03.run import estimator

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    x, y, ids, t, q, s, _, _, _ = inputs(tag)
    with np.load(OUT / f"{tag}_flags.npz") as z:
        for k, v in (("t", t), ("q", q), ("training", ids[t]), ("ids", ids[q])):
            np.testing.assert_array_equal(z[k], v)
        flags = z["flags"]
    at = np.searchsorted(t, s)
    np.testing.assert_array_equal(t[at], s)
    with threadpool_limits(1):
        for arm, flag in enumerate(flags):
            path = OUT / f"{tag}_{arm}.npz"
            labels = 2 * y[s].astype(int) + flag[at]
            if not path.exists():
                model = estimator(4, False)
                model.fit(x.iloc[s], labels)
                np.testing.assert_array_equal(model.classes_, np.arange(4))
                joint = np.concatenate(
                    [model.predict_proba(x.iloc[q[i : i + 256]]) for i in range(0, len(q), 256)]
                ).astype(float)
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp,
                    joint=joint,
                    training=ids[s],
                    targets=labels,
                    q=q,
                    ids=ids[q],
                    query_flag=flag[len(t) :],
                    source=sha256(OUT / f"{tag}_flags.npz"),
                )
                tmp.replace(path)
            print(tag, arm, flush=True)


if __name__ == "__main__":
    worker(sys.argv[1])
