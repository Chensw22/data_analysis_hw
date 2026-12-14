"""Refit the stack with separate bookings, or hold out contiguous blocks of 64 or 128 order numbers."""

import argparse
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
REPEAT_SEED = 20270101
DIR = OUT / "booking3"
BLOCK_DIR = OUT / "block64"
BLOCK_SEED = 20261227
WIDTH = 64
MACRO_SEED = 20270113
MACRO_WIDTH = 128


def output_dir(blocked, repeat, macro=False, seed=None):
    if sum((blocked, repeat, macro, seed is not None)) > 1:
        raise ValueError("Choose a single partition")
    if seed is not None:
        return OUT / f"booking3_{seed}"
    if macro:
        return OUT / "block128"
    if repeat:
        return OUT / f"booking3_{REPEAT_SEED}"
    return BLOCK_DIR if blocked else DIR


def partition(g, n, blocked=False, *, repeat=False, macro=False, seed=None):
    if blocked or macro:
        seed, width, count = (MACRO_SEED, MACRO_WIDTH, 3) if macro else (BLOCK_SEED, WIDTH, 4)
        groups, idx = np.unique((g[:n] - 1) // width, return_inverse=True)
        return (np.random.default_rng(seed).permutation(len(groups)) % count)[idx]
    orders, idx = np.unique(g[:n], return_inverse=True)
    if seed is None:
        seed = REPEAT_SEED if repeat else SEED
    return (np.random.default_rng(seed).permutation(len(orders)) % 3)[idx]


def split(g, n, k, blocked=False, *, repeat=False, macro=False, seed=None):
    fold = partition(g, n, blocked, repeat=repeat, macro=macro, seed=seed)
    t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
    assert not np.intersect1d(g[t], g[q]).size
    if blocked or macro:
        width = MACRO_WIDTH if macro else WIDTH
        assert not np.intersect1d((g[t] - 1) // width, (g[q] - 1) // width).size
    return t, q


def predict(k, blocked=False, *, repeat=False, macro=False, seed=None):
    import torch

    torch.set_num_threads(3)
    x, y, g, ids = load_manifest()
    directory = output_dir(blocked, repeat, macro, seed)
    t, q = split(g, len(y), k, blocked, repeat=repeat, macro=macro, seed=seed)
    predict_rows(x, y, g, ids, t, q, directory, k, 0.12 if macro or seed is not None else 0.2)


def predict_rows(x, y, g, ids, t, q, directory, k, memory_fraction):
    assert not np.intersect1d(g[t], g[q]).size
    cell, table = profiles(x, g)
    start = time.monotonic()
    sys.path.insert(0, str(SOURCE / "packages"))
    from causilo.v1_5.execution import memory

    memory.EXECUTION_MEMORY_FRACTION = memory_fraction
    factory = model_factory("causilo_full")
    y = y.copy()
    y[q] = -1
    for model_seed in (*SEEDS, 0):
        dest = directory / f"{k}_{model_seed}.npz"
        if dest.exists():
            continue
        if model_seed:
            model = factory().set_params(random_state=model_seed)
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
            dest, t=t, q=ask, ids=ids[ask], labels=y[t], seed=model_seed, weights=WEIGHT, p=p, peak=peak
        )
        print(
            k, model_seed, len(t), len(ask), peak, "MiB", round(time.monotonic() - start, 1), "s", flush=True
        )


def run(blocked=False, *, repeat=False, macro=False, seed=None):
    from experiments.zone_d14.regional import cluster

    directory = output_dir(blocked, repeat, macro, seed)
    directory.mkdir(exist_ok=True)
    x, y, g, ids = load_manifest()
    assert sha256(SOURCE / "model.safetensors") == WEIGHT
    env = dict(
        os.environ, DYLD_LIBRARY_PATH=str(ROOT / ".venv-tabpfn/lib/python3.12/site-packages/torch/lib")
    )
    for k in range(4 if blocked else 3):
        t, q = split(g, len(y), k, blocked, repeat=repeat, macro=macro, seed=seed)
        if not all((directory / f"{k}_{s}.npz").exists() for s in (*SEEDS, 0)):
            subprocess.run(
                [
                    str(ROOT / ".venv-tabpfn/bin/python"),
                    "-Bu",
                    "-m",
                    "experiments.local_d14.booking3",
                    str(k),
                    *(["--blocks"] if blocked else []),
                    *(["--repeat"] if repeat else []),
                    *(["--block128"] if macro else []),
                    *(["--seed", str(seed)] if seed is not None else []),
                ],
                cwd=ROOT,
                env=env,
                check=True,
            )
        cluster(x, g, t, q, k, out=directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", type=int, nargs="?")
    partition_args = parser.add_mutually_exclusive_group()
    partition_args.add_argument("--blocks", action="store_true")
    partition_args.add_argument("--repeat", action="store_true")
    partition_args.add_argument("--block128", action="store_true")
    partition_args.add_argument("--seed", type=int, help="Shuffle whole bookings with a separate seed")
    args = parser.parse_args()
    with threadpool_limits(3 if args.fold is not None else 1):
        if args.fold is not None:
            predict(args.fold, args.blocks, repeat=args.repeat, macro=args.block128, seed=args.seed)
        else:
            run(args.blocks, repeat=args.repeat, macro=args.block128, seed=args.seed)
