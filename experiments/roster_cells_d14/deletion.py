"""Leave out one quarter of training bookings inside each outer split for candidate 20."""

import os
import resource
import subprocess
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.replication_d14.run import split as booking_partition
from experiments.roster_cells_d14.worker import (
    OUT,
    SEED,
    REDUCED,
    SOURCE,
    WEIGHT,
    TAGS,
    ROOT,
    forecast,
    load_manifest,
    profiles,
    sha256,
    split,
)


def groups(tag, g, cell):
    t, q = split(tag)
    assert not np.intersect1d(g[t], g[q]).size
    folds = booking_partition(g[t], len(t))
    subsets = [t[(folds != k) & (cell[t] < 2)] for k in range(4)]
    for k, train in enumerate(subsets):
        assert not np.isin(g[t[folds == k]], g[train]).any()
    return subsets, q[cell[q] < 2]


def fit(tag):
    import torch

    sys.path.insert(0, str(SOURCE / "packages"))
    torch.set_num_threads(3)
    x, y, g, ids = load_manifest()
    cell, table = profiles(x, g)
    subsets, q = groups(tag, g, cell)
    p = np.full((4, len(q)), np.nan)
    evidence = {}
    for j, t in enumerate(subsets):
        assert t.max() < len(y)
        evidence[f"t{j}"] = t
        evidence[f"labels{j}"] = y[t]
        for k in (0, 1):
            train = t[cell[t] == k]
            loc = np.flatnonzero(cell[q] == k)
            p[j, loc] = forecast(table.iloc[train], y[train], table.iloc[q[loc]], SEED)[:, 1]
    assert np.isfinite(p).all()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    np.savez_compressed(
        OUT / f"delete_{tag}.npz",
        ids=ids[q],
        q=q,
        p=p,
        cell=cell[q],
        seed=SEED,
        weights=WEIGHT,
        peak_mib=peak,
        **evidence,
    )
    print(tag, len(q), round(p.std(0).mean(), 4), round(peak), "MiB", flush=True)


def run():
    assert sha256(SOURCE / "model.safetensors") == WEIGHT
    x, y, g, ids = load_manifest()
    cell, _ = profiles(x, g)
    subsets, q = groups("full", g, cell)
    for name, t in zip(REDUCED, subsets, strict=True):
        with np.load(OUT / f"earth_{name}.npz") as z:
            for k, value in dict(t=t, labels=y[t], q=q, ids=ids[q], weights=WEIGHT).items():
                np.testing.assert_array_equal(z[k], value)
    env = dict(
        os.environ, DYLD_LIBRARY_PATH=str(ROOT / ".venv-tabpfn/lib/python3.12/site-packages/torch/lib")
    )
    for tag in sorted(TAGS, key=lambda k: (not k.startswith("fresh"), k)):
        if tag == "full" or (OUT / f"delete_{tag}.npz").exists():
            continue
        subprocess.run(
            [
                str(ROOT / ".venv-tabpfn/bin/python"),
                "-Bu",
                "-m",
                "experiments.roster_cells_d14.deletion",
                tag,
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    with threadpool_limits(3):
        if len(sys.argv) > 1:
            fit(sys.argv[1])
        else:
            run()
