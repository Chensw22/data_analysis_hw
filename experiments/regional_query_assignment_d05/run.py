"""Match unlabeled query coverage to a fixed-capacity in-context training set."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from sklearn.cluster import KMeans
from kaggle_workflow import sha256
from scored_context_incumbent import ART
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.independent_booking_partition_d05.worker import predict
from experiments.tabicl_row_representation_d03.run import four
from experiments.tabicl_row_representation_d03 import run as original

OUT = ART / "regional_query_assignment_d05"
REPORT = ROOT / "reports" / OUT.name
CAP = 2048


def selection(coords, pool, q, labels, seed, cap=CAP):
    assert len(pool) == 2 * cap
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(q)
    slots = np.resize(shuffled, cap)
    dist = cdist(coords[shuffled], coords[pool], metric="sqeuclidean")
    # Equal demands differ by at most one; each selected donor serves one slot.
    demands = np.arange(cap) % len(shuffled)
    row, col = linear_sum_assignment(dist[demands])
    np.testing.assert_array_equal(row, np.arange(cap))
    assert len(np.unique(col)) == cap
    bins = (np.arange(len(pool)) * 20 // len(pool)) * 2 + labels[pool].astype(int)
    perm = np.arange(len(pool))
    for v in np.unique(bins):
        ix = np.flatnonzero(bins == v)
        perm[ix] = rng.permutation(ix)
    control = perm[col]
    np.testing.assert_array_equal(bins[col], bins[control])
    return slots, pool, col, control, float(dist[demands, col].mean()), float(dist[demands, control].mean())


def data(tag):
    if tag.startswith("alt"):
        x, y, g, ids = four.load_manifest()
        for col in x.select_dtypes(include=["object", "string"]):
            x[col] = x[col].astype(object).where(x[col].notna(), np.nan)
        src = ART / "independent_booking_partition_d05" / f"fold{int(tag[3:])}.npz"
        with np.load(src) as z:
            t, q = z["t"], z["q"]
            ct = z["coordinates"]
            routes = z["route"]
            base = z["regional"]
            support = z["regional_support"]
    else:
        x, y, ids, t, q, s, support, routes, _ = inputs(tag)
        src = ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz"
        with np.load(src) as z:
            ct = z["coords"]
            np.testing.assert_array_equal(z["parent"], routes)
        base = np.full(len(q), np.nan)
        for c in range(6):
            with np.load(original.OUT / f"{tag}_cluster{c}.npz") as z:
                mask = routes == c
                np.testing.assert_array_equal(z["query"], q[mask])
                np.testing.assert_array_equal(z["support"], support[c])
                base[mask] = z["p"]
    coords = np.full((len(ids), ct.shape[1]), np.nan)
    coords[np.r_[t, q]] = ct
    assert not np.intersect1d(ids[t].astype("U4"), ids[q].astype("U4")).size
    model = KMeans(n_clusters=6, n_init=10, algorithm="lloyd", random_state=441).fit(ct[: len(t)])
    np.testing.assert_array_equal(model.predict(ct[len(t) :]), routes)
    distances = model.transform(ct[: len(t)])
    pools = np.stack([t[np.argsort(d, kind="stable")[: 2 * CAP]] for d in distances.T])
    np.testing.assert_array_equal(np.sort(pools[:, :CAP], axis=1), support)
    return x, y, ids, t, q, support, routes, coords, pools, base, src


def run(tag):
    x, y, ids, t, q, support, routes, coords, pools, base, src = data(tag)
    proto = sha256(REPORT / "protocol.json")
    source = sha256(src)
    models = np.full((2, len(q)), np.nan)
    for c in range(6):
        ix = q[routes == c]
        if not len(ix):
            continue
        path = OUT / f"{tag}_region{c}.npz"
        current = False
        if path.exists():
            with np.load(path) as z:
                current = (
                    np.array_equal(z["pool"], pools[c])
                    and z["protocol"].item() == proto
                    and z["source"].item() == source
                )
        if not current:
            slots, pool, col, sham, cost, null_cost = selection(coords, pools[c], ix, y, 7851 + c)
            np.testing.assert_array_equal(np.sort(pool[:CAP]), support[c])
            subsets = np.sort(np.stack([pool[col], pool[sham]]), axis=1)
            p = np.stack([predict(x, y, rows, ix) for rows in subsets])
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                q=ix,
                ids=ids[ix],
                t=t,
                slots=slots,
                pool=pool,
                col=col,
                sham=sham,
                subsets=subsets,
                labels=y[subsets],
                p=p,
                protocol=proto,
                source=source,
                cost=cost,
                null_cost=null_cost,
            )
            tmp.replace(path)
        with np.load(path) as z:
            np.testing.assert_array_equal(z["q"], ix)
            np.testing.assert_array_equal(z["labels"], y[z["subsets"]])
            assert z["protocol"].item() == proto and z["source"].item() == source
            models[:, routes == c] = z["p"]
    assert np.isfinite(models).all() and np.isfinite(base).all()
    dest = OUT / f"{tag}.npz"
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        p=models,
        base=base,
        routes=routes,
        protocol=proto,
        source=source,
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
