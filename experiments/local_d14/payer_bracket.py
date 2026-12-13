"""Compare numeric age with an ordinal bracket in each of the four payer contexts."""

import os
import resource
import subprocess
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.roster_cells_d14.worker import (
    profiles,
    OUT,
    SEED,
    SOURCE,
    WEIGHT,
    ROOT,
    sha256,
    forecast,
    load_manifest,
    split,
)


def path(tag):
    return OUT / f"age_{tag}.npz"


def queries(tag, cell):
    t, q = split(tag)
    return t, q[cell[q] < 4]


def predict(tag):
    import torch

    sys.path.insert(0, str(SOURCE / "packages"))
    torch.set_num_threads(3)
    x, y, g, ids = load_manifest()
    cell, frame = profiles(x, g)
    t, q = queries(tag, cell)
    assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
    # Replace only Age. All non-missing payers are at least 13.
    age = frame.Age.to_numpy()
    coded = np.digitize(age, [18, 25]).astype(float)
    coded[~np.isfinite(age)] = np.nan
    frame["Age"] = coded
    pred = np.full(len(q), np.nan)
    for j in range(4):
        loc = np.flatnonzero(cell[q] == j)
        use = t[cell[t] == j]
        assert len(use) <= 2048
        pred[loc] = forecast(frame.iloc[use], y[use], frame.iloc[q[loc]], SEED)[:, 1]
    assert np.all((pred > 0) & (pred < 1))
    peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    print(tag, len(q), peak, "MiB", flush=True)
    np.savez_compressed(
        path(tag), t=t, q=q, ids=ids[q], labels=y[t], weights=WEIGHT, seed=SEED, pred=pred, peak=peak
    )


def run():
    assert sha256(SOURCE / "model.safetensors") == WEIGHT
    env = dict(
        os.environ, DYLD_LIBRARY_PATH=str(ROOT / ".venv-tabpfn/lib/python3.12/site-packages/torch/lib")
    )
    for tag in [f"{p}{i}" for p, count in [("fresh", 4), ("alt", 5), ("fold", 5)] for i in range(count)] + [
        "full"
    ]:
        if not path(tag).exists():
            subprocess.run(
                [
                    str(ROOT / ".venv-tabpfn/bin/python"),
                    "-Bu",
                    "-m",
                    "experiments.local_d14.payer_bracket",
                    tag,
                ],
                env=env,
                cwd=ROOT,
                check=True,
            )


if __name__ == "__main__":
    with threadpool_limits(3):
        if len(sys.argv) == 1:
            run()
        else:
            predict(sys.argv[1])
