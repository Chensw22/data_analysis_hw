"""Refit the complete stack on a third, label-free partition of bookings."""

import os
import subprocess
import sys
import resource
import time
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.local_d14.aligned_global import (
    ROOT,
    OUT,
    SEEDS,
    WEIGHT,
    SOURCE,
    sha256,
    model_factory,
    load_manifest,
)
from experiments.roster_cells_d14.worker import profiles, forecast

SEED = 20261217
DIR = OUT / "booking3"


def partition(g, n):
    orders, idx = np.unique(g[:n], return_inverse=True)
    return (np.random.default_rng(SEED).permutation(len(orders)) % 3)[idx]


def split(g, n, k):
    fold = partition(g, n)
    t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
    assert not np.intersect1d(g[t], g[q]).size
    return t, q


def predict(k):
    import torch

    torch.set_num_threads(3)
    x, y, g, ids = load_manifest()
    t, q = split(g, len(y), k)
    cell, table = profiles(x, g)
    start = time.monotonic()
    sys.path.insert(0, str(SOURCE / "packages"))
    from causilo.v1_5.execution import memory

    memory.EXECUTION_MEMORY_FRACTION = 0.2
    factory = model_factory("causilo_full")
    for seed in (*SEEDS, 0):
        dest = DIR / f"{k}_{seed}.npz"
        if dest.exists():
            continue
        if seed:
            model = factory().set_params(random_state=seed)
            assert model.max_context is None and model.mode == "default"
            model.fit(x.iloc[t], y[t])
            ask = q
            p = model.predict_proba(x.iloc[q])[:, 1]
            del model
        else:
            ask = q[cell[q] < 2]
            p = np.full(len(ask), np.nan)
            for j in [0, 1]:
                a = t[cell[t] == j]
                b = cell[ask] == j
                p[b] = forecast(table.iloc[a], y[a], table.iloc[ask[b]], SEEDS[0])[:, 1]
        assert np.all((p > 0) & (p < 1))
        peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
        np.savez_compressed(
            dest, t=t, q=ask, ids=ids[ask], labels=y[t], seed=seed, weights=WEIGHT, p=p, peak=peak
        )
        print(k, seed, len(t), len(ask), peak, "MiB", round(time.monotonic() - start, 1), "s", flush=True)


def run():
    from experiments.zone_d14.regional import cluster

    DIR.mkdir(exist_ok=True)
    x, y, g, ids = load_manifest()
    assert sha256(SOURCE / "model.safetensors") == WEIGHT
    env = dict(
        os.environ, DYLD_LIBRARY_PATH=str(ROOT / ".venv-tabpfn/lib/python3.12/site-packages/torch/lib")
    )
    for k in range(3):
        t, q = split(g, len(y), k)
        if not all((DIR / f"{k}_{s}.npz").exists() for s in (*SEEDS, 0)):
            subprocess.run(
                [
                    str(ROOT / ".venv-tabpfn/bin/python"),
                    "-Bu",
                    "-m",
                    "experiments.local_d14.booking3",
                    str(k),
                ],
                cwd=ROOT,
                env=env,
                check=True,
            )
        cluster(x, g, t, q, k, out=DIR)


if __name__ == "__main__":
    with threadpool_limits(3 if len(sys.argv) > 1 else 1):
        if len(sys.argv) > 1:
            predict(int(sys.argv[1]))
        else:
            run()
