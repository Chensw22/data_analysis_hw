"""Fit a paying Earth-only Causilo and evaluate equal-total fee permutations.

Use a separate process per fold so that the attention cache is released.
"""

import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits
from experiments.lightpfn_d02.run import load_manifest
from kaggle_workflow import sha256

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
OUT = ART / "earth_d14"
SOURCE = ART / "causilo_d02"
WEIGHT = "b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2"
FEES = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
# Preserve the total and the number of missing and positive charges.
SWAPS = {
    "raw": (),
    "retail": ((1, 2),),
    "leisure": ((3, 4),),
    "both": ((1, 2), (3, 4)),
    "room_spa": ((0, 3),),
    "room_vr": ((0, 4),),
    "cross": ((1, 3),),
}
TAGS = [f"{k}{i}" for k, n in [("fold", 5), ("alt", 5), ("fresh", 4)] for i in range(n)] + ["full"]


def split(tag):
    if tag.startswith("fresh"):
        path = ART / f"replication_d14/fold{tag[-1]}.npz"
    elif tag.startswith("alt"):
        path = ART / f"independent_booking_partition_d05/fold{tag[-1]}.npz"
    else:
        path = ART / f"tabicl_hierarchical_regions_d04/{tag}_geometry.npz"
    with np.load(path) as z:
        return z["t" if "t" in z else "train"], z["q"]


def paying(frame):
    return (
        frame.HomePlanet.eq("Earth").fillna(False).to_numpy(bool) & frame[FEES].gt(0).any(axis=1).to_numpy()
    )


def predict(tag, members, seed):
    import torch

    sys.path.insert(0, str(SOURCE / "packages"))
    from causilo import CausiloClassifier

    assert tag in TAGS
    torch.set_num_threads(3)
    start = time.monotonic()
    x, y, g, ids = load_manifest()
    t, q = split(tag)
    assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
    active = paying(x)
    t, q = t[active[t]], q[active[q]]
    fields = ["HomePlanet", "CryoSleep", "VIP"]
    assert (x.loc[active, fields].nunique() == 1).all()
    x = x.drop(columns=fields)
    if len(t) > 2048:
        t = np.sort(np.random.default_rng(seed).choice(t, 2048, replace=False))
    model = CausiloClassifier(
        checkpoint_path=SOURCE / "model.safetensors",
        device="cpu",
        random_state=seed,
        n_estimators=members,
        max_context=2048,
        use_kv_cache=True,
    )
    model.fit(x.iloc[t], y[t])
    raw = x.iloc[q].copy()
    costs = raw[FEES].to_numpy()
    pred = {}
    for label, swaps in SWAPS.items():
        order = np.arange(5)
        for a, b in swaps:
            order[[a, b]] = order[[b, a]]
        moved = costs[:, order]
        idx = (
            np.flatnonzero(np.any(np.nan_to_num(costs, nan=-1) != np.nan_to_num(moved, nan=-1), axis=1))
            if swaps
            else np.arange(len(q))
        )
        frame = raw.iloc[idx].copy()
        frame[FEES] = moved[idx]
        np.testing.assert_array_equal(frame[FEES].sum(axis=1, min_count=5).to_numpy(), frame.TotalPaid)
        p = pred["raw"].copy() if swaps else np.full(len(q), np.nan)
        if len(idx):
            p[idx] = np.concatenate(
                [model.predict_proba(frame.iloc[i : i + 64])[:, 1] for i in range(0, len(idx), 64)]
            )
        assert np.isfinite(p).all()
        pred[label] = p
    elapsed = time.monotonic() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    path = OUT / f"{tag}_{members}_{seed}.npz"
    np.savez_compressed(
        path,
        ids=ids[q],
        q=q,
        support=t,
        labels=y[t],
        weights=WEIGHT,
        members=members,
        seed=seed,
        elapsed=elapsed,
        peak_mib=rss,
        **pred,
    )
    print(path.stem, len(t), len(q), round(elapsed, 1), "seconds", round(rss), "MiB", flush=True)


def run(members=1, seed=441, tags=TAGS):
    assert sha256(SOURCE / "model.safetensors") == WEIGHT
    OUT.mkdir(exist_ok=True)
    env = dict(
        os.environ, DYLD_LIBRARY_PATH=str(ROOT / ".venv-tabpfn/lib/python3.12/site-packages/torch/lib")
    )
    for tag in tags:
        if (OUT / f"{tag}_{members}_{seed}.npz").exists():
            continue
        subprocess.run(
            [
                str(ROOT / ".venv-tabpfn/bin/python"),
                "-Bu",
                "-m",
                "experiments.earth_d14.worker",
                tag,
                str(members),
                str(seed),
            ],
            cwd=ROOT,
            check=True,
            env=env,
        )


if __name__ == "__main__":
    with threadpool_limits(3):
        if len(sys.argv) == 4:
            predict(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
        else:
            for seed in (441, 17771):
                run(seed=seed)
