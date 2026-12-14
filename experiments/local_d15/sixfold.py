"""Refit every branch after adding half of each original held-out fold to the support."""

import os
import subprocess
import sys
import resource
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import booking3 as b

SEED = 20270119
PROTOCOL = "284748d1"
OUT = b.OUT.parent / "local_d15" / PROTOCOL
equal = np.testing.assert_array_equal


def folds(g, n):
    groups, inv = np.unique(g[:n], return_inverse=True)
    index = (np.random.default_rng(SEED).permutation(len(groups)) % 6)[inv]
    old = b.partition(g, n, seed=SEED)
    equal(index % 3, old)
    for k in range(6):
        assert not np.intersect1d(g[:n][index == k], g[:n][index != k]).size
        assert np.all(index[old != k % 3] != k)
    return index


def worker(k, partition=folds, out=OUT):
    import torch

    torch.set_num_threads(3)
    x, y, g, ids = b.load_manifest()
    f = partition(g, len(y))
    t, q = np.flatnonzero(f != k), np.flatnonzero(f == k)
    b.predict_rows(x, y, g, ids, t, q, out, k, 0.12)
    from experiments.local_d14.aligned_regional import tables

    cell = b.profiles(x, g)[0]
    variants, digest, _ = tables(x, g)
    p = np.full(len(q), np.nan)
    for j in range(4):
        train = t[cell[t] == j]
        ask = np.flatnonzero(cell[q] == j)
        p[ask] = b.forecast(variants[1].iloc[train], y[train], variants[1].iloc[q[ask]], 441)[:, 1]
    assert np.array_equal(np.isfinite(p), cell[q] < 4)
    peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    np.savez_compressed(
        out / f"{k}_aligned.npz",
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        p=p,
        seed=441,
        weights=b.WEIGHT,
        digest=digest,
        peak=peak,
    )
    print("aligned", k, len(t), len(q), peak, "MiB", flush=True)


def fit(partition=folds, out=OUT, module="experiments.local_d15.sixfold"):
    from experiments.zone_d14.regional import cluster

    out.mkdir(exist_ok=True, parents=True)
    x, y, g, ids = b.load_manifest()
    f = partition(g, len(y))
    assert b.sha256(b.SOURCE / "model.safetensors") == b.WEIGHT
    print("held counts", np.bincount(f), np.bincount(f % 3), flush=True)
    env = dict(
        os.environ, DYLD_LIBRARY_PATH=str(b.ROOT / ".venv-tabpfn/lib/python3.12/site-packages/torch/lib")
    )
    for k in np.unique(f):
        if not all((out / f"{k}_{tag}.npz").exists() for tag in (*b.SEEDS, 0, "aligned")):
            subprocess.run(
                [
                    str(b.ROOT / ".venv-tabpfn/bin/python"),
                    "-Bu",
                    "-m",
                    module,
                    str(k),
                ],
                cwd=b.ROOT,
                env=env,
                check=True,
            )
        t, q = np.flatnonzero(f != k), np.flatnonzero(f == k)
        cluster(x, g, t, q, k, out=out)
        print("finished", k, len(t), len(q), flush=True)


if __name__ == "__main__":
    with threadpool_limits(1 if len(sys.argv) == 1 else 3):
        if len(sys.argv) == 1:
            fit()
        else:
            worker(int(sys.argv[1]))
