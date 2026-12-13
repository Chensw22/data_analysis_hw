"""Refit the full-context pair on the same label-free four folds as the regional branch."""

import os
import resource
import subprocess
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.lightpfn_d02.run import ROOT, load_manifest, model_factory
from experiments.earth_d14.worker import WEIGHT, SOURCE, sha256, split

OUT = ROOT / "artifacts/complete_d14"
SEEDS = (441, 17771)


def path(k, seed):
    return OUT / f"aligned_{k}_{seed}.npz"


def rows(g, n, k):
    orders, inv = np.unique(g[:n], return_inverse=True)
    folds = (np.random.default_rng(20261214).permutation(len(orders)) % 4)[inv]
    t, q = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
    tt, qq = split(f"fresh{k}")
    np.testing.assert_array_equal(t, tt)
    np.testing.assert_array_equal(q, qq)
    assert not np.intersect1d(g[t], g[q]).size
    return t, q


def predict(k, seed):
    import torch

    torch.set_num_threads(3)
    x, y, g, ids = load_manifest()
    t, q = rows(g, len(y), k)
    assert sha256(SOURCE / "model.safetensors") == WEIGHT
    model = model_factory("causilo_full")().set_params(random_state=seed)
    assert model.max_context is None and model.mode == "default"
    # Reduce the size of activation chunks for the second pass. The CPU
    # planner in Causilo 1.5.1 estimates working space from free RAM.
    # This setting is local to the worker and does not subsample orders.
    if seed == SEEDS[1]:
        from causilo.v1_5.execution import memory

        memory.EXECUTION_MEMORY_FRACTION = 0.25
    start = time.monotonic()
    model.fit(x.iloc[t], y[t])
    p = model.predict_proba(x.iloc[q])[:, 1]
    assert np.all((0 < p) & (p < 1))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    dest = path(k, seed)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, seed=seed, ids=ids[q], t=t, q=q, weights=WEIGHT, labels=y[t], p=p, peak_mib=peak)
    tmp.replace(dest)
    print(k, seed, len(q), round(time.monotonic() - start, 1), "s", round(peak), "MiB", flush=True)


def run():
    OUT.mkdir(exist_ok=True)
    env = dict(
        os.environ, DYLD_LIBRARY_PATH=str(ROOT / ".venv-tabpfn/lib/python3.12/site-packages/torch/lib")
    )
    for seed in SEEDS:
        for k in range(4):
            if path(k, seed).exists():
                continue
            subprocess.run(
                [
                    str(ROOT / ".venv-tabpfn/bin/python"),
                    "-Bu",
                    "-m",
                    "experiments.local_d14.aligned_global",
                    str(k),
                    str(seed),
                ],
                cwd=ROOT,
                env=env,
                check=True,
            )


if __name__ == "__main__":
    with threadpool_limits(3):
        if len(sys.argv) == 1:
            run()
        else:
            predict(*map(int, sys.argv[1:]))
