"""Separate contexts with no subsampling and a matched original-field control."""

import os
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.earth_d14.worker import FEES, ART, ROOT, SOURCE, WEIGHT, TAGS, split, load_manifest, sha256
from experiments.cabin_party_d14.worker import forecast

OUT = ART / "roster_cells_d14"
SEED = 441
SECOND = 17771


def profiles(x, g):
    # Infer missing origins only for routing. Unknown singletons use the
    # broad deck assignment, keeping their original field missing in X.
    home = x.HomePlanet.fillna(x.HomePlanet.groupby(g).transform("first"))
    missing = home.isna()
    earth = (home.eq("Earth").fillna(False) | (missing & x.Deck.isin(["F", "G"]))).to_numpy(bool)
    mars = (home.eq("Mars").fillna(False) | (missing & x.Deck.isin(["D", "E"]))).to_numpy(bool)
    f = x.Deck.eq("F").fillna(False).to_numpy(bool)
    a = x[FEES].to_numpy(float)
    pay = np.nansum(a, axis=1) > 0
    cell = np.where(pay, np.where(earth, np.where(f, 0, 1), np.where(mars, 2, 3)), np.where(earth, 4, 5))
    # Sort within the two service families but retain identity as one
    # categorical permutation per family. Missing amounts come last.
    table = x.drop(columns=FEES + ["TotalPaid"]).copy()
    for label, cols in [("shop", [1, 2]), ("personal", [0, 3, 4])]:
        b = a[:, cols]
        order = np.argsort(-b, axis=1, kind="stable")
        ranked = np.take_along_axis(b, order, axis=1)
        np.testing.assert_array_equal(np.take_along_axis(ranked, np.argsort(order, axis=1), axis=1), b)
        for i in range(len(cols)):
            table[f"{label}_{i}"] = ranked[:, i]
        code = order @ (10 ** np.arange(len(cols)))
        table[f"{label}_order"] = pd.Series(code).astype("string")
        table[f"{label}_total"] = np.nansum(b, axis=1)
    total = np.nansum(a, axis=1)
    table["TotalPaid"] = x.TotalPaid
    table["personal_share"] = table.personal_total / (1 + total)
    table["other_payers"] = np.bincount(g, weights=pay)[g] - pay
    table["other_spend"] = np.bincount(g, weights=total)[g] - total
    table["youngest"] = x.Age.groupby(g).transform("min")
    table["oldest"] = x.Age.groupby(g).transform("max")
    table["signed"] = (x.CabinNumber + 1) * x.Side.map({"P": -1.0, "S": 1.0})
    table["position"] = x.CabinNumber / x.CabinNumber.groupby(x.Deck + x.Side).transform("max")
    table["seat"] = pd.Series(g).groupby(g).cumcount() + 1
    np.testing.assert_array_equal(table.shop_total + table.personal_total, total)
    return cell, table


REDUCED = [f"reduced{i}" for i in range(4)]


def indices(tag, earth, cell):
    if tag in REDUCED:
        t, _ = split("fresh" + tag[-1])
        _, q = split("full")
    else:
        t, q = split(tag)
    return (t[cell[t] < 2], q[cell[q] < 2]) if earth else (t, q)


def worker(tag, earth):
    import torch

    torch.set_num_threads(3)
    sys.path.insert(0, str(SOURCE / "packages"))
    x, y, g, ids = load_manifest()
    cell, table = profiles(x, g)
    t, q = indices(tag, earth, cell)
    assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
    if tag in REDUCED:
        arms = [(table, SEED)]
    elif earth:
        arms = [(table.loc[:, :"personal_share"], SEED)]
        # With a single member all four fresh reruns were identical.
        if tag.startswith("fresh"):
            arms.append((table, SECOND))
    else:
        arms = [(x, SEED), (table, SEED)]
    scores = np.full((len(arms), len(q)), np.nan)
    start = time.monotonic()
    for k in np.unique(cell[q]):
        rows = t[cell[t] == k]
        loc = np.flatnonzero(cell[q] == k)
        assert len(rows) <= 2048 and len(np.unique(y[rows])) == 2
        for j, (features, seed) in enumerate(arms):
            scores[j, loc] = forecast(features.iloc[rows], y[rows], features.iloc[q[loc]], seed)[:, 1]
        print(tag, k, len(rows), len(loc), round(time.monotonic() - start, 1), flush=True)
    assert np.isfinite(scores).all()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    np.savez_compressed(
        OUT / ("earth_" * earth + f"{tag}.npz"),
        ids=ids[q],
        t=t,
        q=q,
        labels=y[t],
        train_cell=cell[t],
        cell=cell[q],
        pred=scores,
        weights=WEIGHT,
        seeds=[seed for _, seed in arms],
        peak_mib=rss,
    )
    print(tag, "peak MiB", round(rss), flush=True)


def run(earth):
    assert sha256(SOURCE / "model.safetensors") == WEIGHT
    OUT.mkdir(exist_ok=True)
    env = dict(
        os.environ, DYLD_LIBRARY_PATH=str(ROOT / ".venv-tabpfn/lib/python3.12/site-packages/torch/lib")
    )
    for tag in sorted(TAGS, key=lambda k: 0 if k.startswith("fresh") else 1) + (REDUCED if earth else []):
        if (OUT / ("earth_" * earth + f"{tag}.npz")).exists():
            continue
        subprocess.run(
            [str(ROOT / ".venv-tabpfn/bin/python"), "-Bu", "-m", "experiments.roster_cells_d14.worker", tag]
            + (["--earth"] if earth else []),
            cwd=ROOT,
            check=True,
            env=env,
        )


if __name__ == "__main__":
    with threadpool_limits(3):
        earth = "--earth" in sys.argv
        if len(sys.argv) > 1 and sys.argv[1] in TAGS + REDUCED:
            worker(sys.argv[1], earth)
        else:
            run(earth)
