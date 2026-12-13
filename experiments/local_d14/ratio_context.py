"""Learn cross-booking bill features inside a compact Causilo instead of as post-fit offsets."""

from pathlib import Path
import argparse
import os
import sys
import time
import resource
import subprocess
import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.roster_cells_d14.worker import (
    ROOT,
    SOURCE,
    WEIGHT,
    sha256,
    forecast,
    load_manifest,
    split,
    FEES,
)
from experiments.local_d14 import bill_ratios as br
from experiments.local_d14.roster_contrasts import CACHE, REPORT, compare, odds, paired

NAMES = ("earth_personal", "earth_retail", "mars")
SEED = 441
PARENT = CACHE / "child_gap.npz"
CURRENT = CACHE / "outer_peak.npz"


def design(x, g):
    data = br.inputs(x, g)
    _, value, service, mars, earth = data
    masks = (earth & service, earth & ~service, mars)
    a, b, c = br.EARTH
    earth_counts = br.counts(g, value, earth, [0, -a, a, -b, b, -c, c, -0.13730, 0.13730])
    mars_counts = br.counts(
        g, value, mars, [0, -br.MARS, br.MARS, -0.00780, 0.00780, -0.10175, -0.08610, -0.20580, 0.20580]
    )
    z, d, u, low, high, left, right, v, w = earth_counts + mars_counts
    extras = np.log1p(earth_counts + mars_counts).T
    regular = np.where(earth, z + (left + right) * 0.5, z)
    forward = np.where(earth, d + high, d)
    reverse = np.where(earth, u + low, u)
    gap = np.log1p(forward) - np.log1p(regular)
    base = x[["Deck", "Side", "CabinNumber", "Age", "BookingSize", "Destination", *FEES]].copy()
    fees = x[FEES].to_numpy(float)
    base["budget"] = value
    base["retail"] = fees[:, 1:3].sum(1)
    base["personal"] = fees[:, [0, 3, 4]].sum(1)
    base["retail_rate"] = base.retail / (1 + base.personal + base.retail)
    richer = base.copy()
    for j, column in enumerate(extras.T):
        richer[f"near_{j}"] = column
    richer["gap"] = gap
    richer["contrast"] = gap / (1 + np.log1p(reverse))
    richer["outer"] = np.log1p(v + w) - np.log1p(regular)
    return masks, (base, richer)


def path(i):
    return CACHE / f"ratio_context_{i}.npz"


def predict(index):
    import torch

    sys.path.insert(0, str(SOURCE / "packages"))
    from causilo.v1_5.execution import memory

    memory.EXECUTION_MEMORY_FRACTION = 0.12
    torch.set_num_threads(3)
    x, y, g, ids = load_manifest()
    masks, frames = design(x, g)
    t, q = split(f"fresh{index}")
    assert not np.intersect1d(g[t], g[q]).size
    use = np.any(masks, axis=0)
    pred = np.full((2, len(q)), np.nan)
    start = time.monotonic()
    for name, mask in zip(NAMES, masks, strict=True):
        rows = t[mask[t]]
        loc = mask[q]
        for j, frame in enumerate(frames):
            pred[j, loc] = forecast(frame.iloc[rows], y[rows], frame.iloc[q[loc]], SEED)[:, 1]
        print(index, name, len(rows), int(loc.sum()), round(time.monotonic() - start, 1), flush=True)
    np.testing.assert_array_equal(np.isfinite(pred).all(0), use[q])
    peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    np.savez_compressed(
        path(index),
        pred=pred,
        q=q,
        t=t,
        y=y[t],
        ids=ids[q],
        peak=peak,
        weights=WEIGHT,
        code=sha256(Path(__file__)),
    )
    print(index, peak, "MiB", flush=True)


def evaluate():
    x, y, g, ids = load_manifest()
    n = len(y)
    masks, _ = design(x, g)
    pred = np.full((2, n), np.nan)
    peaks = []
    folds = []
    for i in range(4):
        t, q = split(f"fresh{i}")
        with np.load(path(i)) as z:
            for k, v in dict(
                t=t, q=q, y=y[t], ids=ids[q], weights=WEIGHT, code=sha256(Path(__file__))
            ).items():
                np.testing.assert_array_equal(z[k], v)
            pred[:, q] = z["pred"]
            peaks.append(int(z["peak"]))
            folds.append(q)
    np.testing.assert_array_equal(np.sort(np.concatenate(folds)), np.arange(n))
    raw, rich = pred
    with np.load(PARENT) as old, np.load(CURRENT) as new:
        for z in (old, new):
            for k, v in dict(y=y, group=g, ids=ids).items():
                np.testing.assert_array_equal(z[k], v)
        before = old["aligned"][:n]
        after = new["aligned"][:n]
    lift = odds(rich) - odds(raw)
    results = {}
    for label, rows in zip(NAMES, masks, strict=True):
        ix = np.flatnonzero(rows[:n])
        assert np.isfinite(pred[:, ix]).all()
        trials = dict(
            inside_model=(raw, lift),
            replace=(after, odds(before) + lift * 0.5 - odds(after)),
            added=(after, lift * 0.5),
            plain=(after, (odds(rich) - odds(after)) * 0.5),
        )
        results[label] = {}
        for key, (base, delta) in trials.items():
            row = compare(y, base, delta, ix)
            row["fold_net"] = [compare(y, base, delta, q[rows[q]])["net"] for q in folds]
            d = np.where(rows[:n], delta, np.nan)
            row["orders"] = paired(g, y, np.where(rows[:n], base, 0.5), d)
            results[label][key] = row
            print(label, key, row["net"], row["log_gain"], row["fold_net"], flush=True)
    report = dict(
        method="Fresh four whole-order folds. Matched Causilo 441 with one member. Same 15 base fields plus 9 cross-order counts on the log scale and three contrasts. Each model uses only its own cell. Primary comparison replaces post-fit ratio offsets by half the matched model logit change from child_gap.",
        limits="Shared development labels. All complete Earth and Mars bills supply unlabeled neighbor counts outside the passenger's own order.",
        controls="inside_model compares new fields to baseline in Causilo, added adds half its change at outer_peak, plain moves halfway from outer_peak to the enriched model in log odds.",
        seed=SEED,
        peak_mib=peaks,
        weights=WEIGHT,
        parent=sha256(PARENT),
        current=sha256(CURRENT),
        validation=results,
    )
    (REPORT / "ratio_context.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def run():
    assert sha256(SOURCE / "model.safetensors") == WEIGHT
    env = dict(
        os.environ, DYLD_LIBRARY_PATH=str(ROOT / ".venv-tabpfn/lib/python3.12/site-packages/torch/lib")
    )
    for i in range(4):
        if not path(i).exists():
            subprocess.run(
                [
                    str(ROOT / ".venv-tabpfn/bin/python"),
                    "-Bu",
                    "-m",
                    "experiments.local_d14.ratio_context",
                    "--fold",
                    str(i),
                ],
                cwd=ROOT,
                env=env,
                check=True,
            )
    evaluate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(4))
    args = parser.parse_args()
    with threadpool_limits(1):
        if args.fold is None:
            run()
        else:
            predict(args.fold)
