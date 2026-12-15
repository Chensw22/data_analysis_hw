"""Fit each global Causilo once for paired held-booking predictions with and without the cabin."""

import os
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15.sixfold import b, SEED, equal

PROTOCOL = "39585a3f"
OUT = b.OUT.parent / "local_d15" / PROTOCOL
FIELDS = ["Deck", "Side", "CabinNumber"]


def run(k, seed):
    x, y, g, ids = b.load_manifest()
    t, q = b.split(g, len(y), k, seed=SEED)
    assert x.shape[1] == 15 and "Transported" not in x and not np.intersect1d(g[t], g[q]).size
    original = x.iloc[q]
    masked = original.copy()
    for field in FIELDS:
        masked[field] = original[field].mask(np.ones(len(q), bool))
    equal(original.dtypes, masked.dtypes)
    assert masked[FIELDS].isna().all().all() and original.drop(columns=FIELDS).equals(
        masked.drop(columns=FIELDS)
    )
    same = original[FIELDS].isna().all(axis=1).to_numpy()
    meta = dict(t=t, q=q, ids=ids[q], labels=y[t], weights=b.WEIGHT, seed=seed)
    with np.load(b.output_dir(False, False, seed=SEED) / f"{k}_{seed}.npz") as src:
        for key, value in meta.items():
            equal(src[key], value)
        expected = src["p"]
    dest = OUT / f"{k}_{seed}.npz"
    if not dest.exists():
        import torch

        torch.set_num_threads(3)
        factory = b.model_factory("causilo_full")
        from causilo.v1_5.execution import memory

        memory.EXECUTION_MEMORY_FRACTION = 0.12
        model = factory().set_params(random_state=seed)
        assert model.max_context is None and model.mode == "default"
        start = time.monotonic()
        print("begin", k, seed, len(t), len(q), flush=True)
        model.fit(x.iloc[t], y[t])
        query = pd.concat([original, masked], ignore_index=True)
        pair = model.predict_proba(query)[:, 1].reshape(2, len(q))
        del model
        peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
        print("fit and predict", k, seed, round(time.monotonic() - start, 1), "s", peak, "MiB", flush=True)
        assert ((pair > 0) & (pair < 1)).all()
        np.testing.assert_allclose(pair[0], expected, atol=1e-5, rtol=0)
        equal(pair[0] >= 0.5, expected >= 0.5)
        np.testing.assert_allclose(pair[0, same], pair[1, same], atol=1e-5, rtol=0)
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **meta, original=pair[0], masked=pair[1], peak=peak)
        tmp.replace(dest)
    with np.load(dest) as saved:
        for key, value in meta.items():
            equal(saved[key], value)
        p = np.stack([saved["original"], saved["masked"]])
        assert p.shape == (2, len(q)) and ((p > 0) & (p < 1)).all()
        np.testing.assert_allclose(p[0], expected, atol=1e-5, rtol=0)
        equal(p[0] >= 0.5, expected >= 0.5)
        np.testing.assert_allclose(p[0, same], p[1, same], atol=1e-5, rtol=0)
        print(
            "verified",
            k,
            seed,
            len(q),
            int(saved["peak"]),
            "MiB",
            abs(p[0] - expected).max(),
            int(same.sum()),
            flush=True,
        )


def generate():
    assert b.sha256(b.SOURCE / "model.safetensors") == b.WEIGHT
    OUT.mkdir(exist_ok=True, parents=True)
    env = dict(
        os.environ, DYLD_LIBRARY_PATH=str(b.ROOT / ".venv-tabpfn/lib/python3.12/site-packages/torch/lib")
    )
    for k in range(3):
        for seed in b.SEEDS:
            subprocess.run(
                [str(b.ROOT / ".venv-tabpfn/bin/python"), "-Bu", "-m", __spec__.name, str(k), str(seed)],
                cwd=b.ROOT,
                env=env,
                check=True,
            )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        generate()
    else:
        with threadpool_limits(3):
            run(int(sys.argv[1]), int(sys.argv[2]))
