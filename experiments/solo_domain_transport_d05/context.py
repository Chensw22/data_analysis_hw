"""Transport grouped examples into a common solo reference context by weighted sampling."""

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

OUT = ROOT / "artifacts/solo_domain_transport_d05"
PROTO = ROOT / "reports" / OUT.name / "context_protocol.json"


def run(tag):
    x, y, ids, t, q, *_ = inputs(tag)
    size = x.pop("BookingSize").to_numpy(int)
    source = OUT / f"{tag}.npz"
    with np.load(source) as z:
        for key, val in (("t", t), ("q", q), ("labels", y[t])):
            np.testing.assert_array_equal(z[key], val)
        weights, ix = z["weights"], z["active"]
    np.testing.assert_array_equal(q[size[q] == 1], ix)
    dest = OUT / f"{tag}_context.npz"
    if dest.exists():
        with np.load(dest) as z:
            assert z["source"].item() == sha256(source) and z["protocol"].item() == sha256(PROTO)
            np.testing.assert_array_equal(z["ids"], ids[ix])
        return
    rng = np.random.default_rng(728)
    solos = rng.choice(t[size[t] == 1], size=1024, replace=False)
    counts = np.bincount(y[solos], minlength=2)
    keys = rng.exponential(size=len(t))
    support, predictions = [], []
    for w in weights:
        extra = []
        for c in (0, 1):
            candidates = np.flatnonzero((size[t] > 1) & (y[t] == c))
            chosen = candidates[np.argsort(keys[candidates] / w[candidates], kind="stable")[: counts[c]]]
            extra.extend(t[chosen])
        np.testing.assert_array_equal(np.bincount(y[extra]), counts)
        s = np.sort(np.r_[solos, extra])
        assert (
            len(np.unique(s)) == 2048 and not np.intersect1d(ids[s].astype("U4"), ids[ix].astype("U4")).size
        )
        predictions.append(predict(x.iloc[s], y[s], x, ix)[:, 1])
        support.append(s)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        q=q,
        active=ix,
        ids=ids[ix],
        t=t,
        labels=y[t],
        support=support,
        solo=solos,
        scores=predictions,
        source=sha256(source),
        protocol=sha256(PROTO),
    )
    tmp.replace(dest)
    print(tag, len(ix), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        for tag in sys.argv[1:]:
            run(tag)
