"""Learn both direct and conditional evidence from observable neighboring training cabins."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from experiments.flanking_cabin_classes_d05.neighbors import lookup
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_row_representation_d03.run import estimator
from experiments.tabicl_receipt_auth_d05.worker import predict

OUT = ROOT / "artifacts/flanking_cabin_classes_d05"


def run(tag):
    x, y, ids, t, q, s, *_ = inputs(tag)
    assert not np.intersect1d(ids[t].astype("U4"), ids[q].astype("U4")).size
    ask = np.r_[s, q]
    counts, donors = lookup(x, ids, y, t, ask)
    file = OUT / f"{tag}.npz"
    if file.exists():
        with np.load(file) as z:
            for key, v in (("s", s), ("q", q), ("ids", ids[q]), ("lookup", counts), ("donors", donors)):
                np.testing.assert_array_equal(z[key], v)
        return
    direct, joint = [], []
    for v in counts:
        table = x.copy()
        ctx = np.full(len(ids), np.nan)
        ctx[ask] = np.where(v == 3, np.nan, v)
        table["FlankingTransportedCount"] = ctx
        direct.append(predict(table.iloc[s], y[s], table, q)[:, 1])
        classes = 4 * y[s].astype(int) + v[: len(s)]
        enc = np.unique(classes)
        model = estimator(4, False)
        model.fit(x.iloc[s], classes)
        np.testing.assert_array_equal(model.classes_, enc)
        p = np.concatenate(
            [model.predict_proba(x.iloc[q[i : i + 512]]) for i in range(0, len(q), 512)]
        ).astype(float)
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        out = np.zeros((len(q), 8))
        out[:, enc] = p
        joint.append(out)
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        s=s,
        context=ids[s],
        labels=y[s],
        q=q,
        ids=ids[q],
        t=t,
        lookup=counts,
        donors=donors,
        direct=direct,
        joint=joint,
        size=x.BookingSize.to_numpy(int)[q],
    )
    tmp.replace(file)
    print(tag, len(q), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        for tag in sys.argv[1:]:
            run(tag)
