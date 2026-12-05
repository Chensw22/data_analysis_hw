"""Predict the observed price or allocation rank jointly with transport in a common context."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from experiments.budget_edge_density_d05.worker import rows, ART, FEES, CATEGORIES
from experiments.tabicl_receipt_auth_d05.worker import predict
from experiments.receipt_rank_context_d05.ranks import ranked
from kaggle_workflow import sha256

OUT = ART / "receipt_rank_context_d05"
REPORT = ROOT / "reports" / OUT.name


def run(tag, allocation):
    x, y, g, ids, value, valid, count = rows(allocation)
    home = x.HomePlanet.to_numpy()
    face = x[["Used" + c for c in FEES]].to_numpy() @ (1 << np.arange(5))
    for c in CATEGORIES:
        x[c] = x[c].astype(object)
        x.loc[x[c] == "__MISSING__", c] = np.nan
    with np.load(ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz") as z:
        q, t = z["q"], z["train"]
        np.testing.assert_array_equal(ids[q], z["ids"])
    eligible = t[valid[t]]
    ix = q[valid[q]]
    s = np.sort(np.random.default_rng(334).choice(eligible, size=2048, replace=False))
    assert not np.intersect1d(g[t], g[q]).size
    ranks, bins = ranked(value, eligible, np.r_[s, ix], ids, home, face, count)
    name = "allocation" if allocation else "budget"
    dest = OUT / f"{tag}_{name}.npz"
    if dest.exists():
        with np.load(dest) as z:
            for k, v in (("s", s), ("bins", bins), ("ids", ids[ix])):
                np.testing.assert_array_equal(z[k], v)
        return
    actual = bins[: len(s)]
    fake = actual.copy()
    rng = np.random.default_rng(801)
    cells = pd.DataFrame(dict(y=y[s], home=home[s], face=face[s]))
    for members in cells.groupby(list(cells), sort=True, dropna=False).indices.values():
        fake[members] = rng.permutation(actual[members])
    base = predict(x.iloc[s], y[s], x, ix)[:, 1]
    direct = []
    joints = []
    for v in (actual, fake):
        feature = np.full(len(x), np.nan)
        feature[s] = v
        feature[ix] = bins[len(s) :]
        aug = x.assign(ConditionalRankBand=feature)
        direct.append(predict(aug.iloc[s], y[s], aug, ix)[:, 1])
        levels = 4 * y[s] + v
        classes = np.unique(levels)
        np.testing.assert_array_equal(classes, np.arange(8))
        joints.append(predict(x.iloc[s], levels, x, ix))
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        s=s,
        support=ids[s],
        eligible=eligible,
        active=ix,
        ids=ids[ix],
        labels=y[s],
        ranks=ranks,
        bins=bins,
        training=[actual, fake],
        base=base,
        direct=direct,
        joint=joints,
        protocol=sha256(REPORT / "protocol.json"),
    )
    tmp.replace(dest)
    print(tag, len(ix), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        for tag in sys.argv[2:]:
            run(tag, sys.argv[1] == "allocation")
