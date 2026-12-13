"""Paired views for passengers routed to Earth without any reported positive fee."""

import os
import sys
import resource
import subprocess
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.roster_cells_d14.worker import (
    ROOT,
    SOURCE,
    TAGS,
    SEED,
    FEES,
    WEIGHT,
    profiles,
    split,
    forecast,
    load_manifest,
    sha256,
)

OUT = ROOT / "artifacts/earth_zero_d14"
NAMES = ["compact", "roles", "starboard"]


def design(x, g, ids):
    # This is one pre-existing cell. Only change the columns, never which
    # people supply the labels. Keep an explicit count of missing charges.
    cell, _ = profiles(x, g)
    active = cell == 4
    compact = x[["Deck", "Side", "CabinNumber", "Destination", "Age", "BookingSize", "CryoSleep"]].copy()
    compact["unknown_charges"] = x[FEES].isna().sum(axis=1)
    raw = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{k}.csv", usecols=["PassengerId", "Name"])
            for k in ["train", "test"]
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(raw.PassengerId, ids)
    surname = raw.Name.str.split().str[-1]
    within = surname.groupby([g, surname]).transform("size")
    size = x.BookingSize.to_numpy()
    roles = compact.copy()
    roles["same_surname"] = within - 1
    roles["surnames"] = surname.groupby(g).transform("nunique")
    roles["seat"] = raw.PassengerId.str[-2:].astype(int)
    money = x[FEES].fillna(0.0)
    total = money.sum(axis=1)
    personal = money.RoomService + money.Spa + money.VRDeck

    def peers(v):
        a = v.astype(float)
        return a.groupby(g).transform("sum") - a

    roles["paid_peers"] = peers(total > 0)
    roles["sleep_peers"] = peers(x.CryoSleep.eq("True").fillna(False))
    roles["children"] = peers(x.Age.lt(13))
    roles["age_rank"] = x.Age.groupby(g).rank(method="average", pct=True)
    roles["age_gap"] = x.Age.groupby(g).transform("max") - x.Age
    roles["other_age"] = peers(x.Age.fillna(28)) / np.maximum(size - 1, 1)
    roles["party_fees"] = np.log1p(peers(total))
    roles["party_personal"] = peers(personal) / (1 + peers(total))
    for field in ("Deck", "Destination", "Side"):
        v = x[field]
        roles["same_" + field] = v.groupby([g, v]).transform("size") - 1
    # Check whether the port-side coordinate adds information over knowing
    # the side alone. The starboard view has no order identifier or name.
    star = roles.copy()
    star.loc[star.Side.eq("P").fillna(False), "CabinNumber"] = np.nan
    return active, [compact, roles, star]


def fit(tag):
    import torch

    torch.set_num_threads(3)
    sys.path.insert(0, str(SOURCE / "packages"))
    x, y, g, ids = load_manifest()
    active, views = design(x, g, ids)
    t, q = split(tag)
    assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
    t, q = t[active[t]], q[active[q]]
    assert len(t) <= 2048
    scores = np.stack([forecast(table.iloc[t], y[t], table.iloc[q], SEED)[:, 1] for table in views])
    assert np.all((scores > 0) & (scores < 1))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    np.savez_compressed(
        OUT / f"{tag}.npz",
        ids=ids[q],
        t=t,
        q=q,
        labels=y[t],
        p=scores,
        seed=SEED,
        weights=WEIGHT,
        fields=[len(v.columns) for v in views],
        names=NAMES,
        peak_mib=peak,
    )
    print(tag, len(t), len(q), round(peak), "MiB", flush=True)


def run():
    OUT.mkdir(exist_ok=True)
    assert sha256(SOURCE / "model.safetensors") == WEIGHT
    env = dict(
        os.environ, DYLD_LIBRARY_PATH=str(ROOT / ".venv-tabpfn/lib/python3.12/site-packages/torch/lib")
    )
    for tag in sorted(TAGS, key=lambda k: 0 if k.startswith("fresh") else 1 if k.startswith("alt") else 2):
        if (OUT / f"{tag}.npz").exists():
            continue
        subprocess.run(
            [str(ROOT / ".venv-tabpfn/bin/python"), "-Bu", "-m", "experiments.earth_zero_d14.worker", tag],
            cwd=ROOT,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    with threadpool_limits(3):
        if len(sys.argv) == 1:
            run()
        else:
            fit(sys.argv[1])
