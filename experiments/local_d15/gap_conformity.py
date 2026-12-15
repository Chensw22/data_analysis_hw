"""Recover both historical distance corrections for the omitted queries."""

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.booking_conformity_ranks_d04 import run as ranks

from experiments.local_d15.gap_scope import ORDERS, PREFIX, PROTOCOL, SIZES

CACHE = ranks.ART / "local_d15" / PROTOCOL
REPORT = ranks.ROOT / f"reports/local_d15/{PREFIX}_conformity.json"
TRAIN = ranks.ROOT / "data/official/train.csv"
equal = np.testing.assert_array_equal


def roster():
    df = pd.concat(
        [
            pd.read_csv(TRAIN.with_name(part + ".csv"), usecols=["PassengerId", "HomePlanet", "CryoSleep"])
            for part in ("train", "test")
        ],
        ignore_index=True,
    )
    ids = df.PassengerId.to_numpy(str)
    states = (
        df.HomePlanet.fillna("?") + "/" + df.CryoSleep.map({True: "S", False: "A"}).fillna("?")
    ).to_numpy(str)
    return ids, ids.astype("U4").astype(int), states


def train_labels(ids, t):
    # Only this fold's training bookings supply outcomes.
    allowed = set(t + 1)
    df = pd.read_csv(
        TRAIN, usecols=["PassengerId", "Transported"], skiprows=lambda i: i > 0 and i not in allowed
    )
    equal(df.PassengerId, ids[np.sort(t)])
    y = np.full(len(ids), -1, int)
    y[np.sort(t)] = df.Transported.to_numpy(int)
    assert np.isin(y[t], [0, 1]).all()
    return y


def replay(k, ids, g, states, t, q, ask, coords):
    tag = f"fold{k}"
    geom = ranks.ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz"
    base = ranks.ART / "tabicl_row_representation_d03" / f"{tag}_geometry.npz"
    with np.load(geom) as src:
        equal(src["train"], t)
        equal(src["q"], q)
        equal(src["ids"], ids[q])
        assert src["source_hash"].item() == ranks.sha256(base)
        anchor = src["anchor"]
        z = np.full((len(ids), 32), np.nan)
        z[np.r_[t, q]] = src["coords"]
    assert len(anchor) == 2048 and np.isin(anchor, t).all()
    held = np.r_[q, ask]
    assert len(np.unique(held)) == len(held) and not np.intersect1d(g[t], g[held]).size
    assert coords.shape == (len(ask), 32) and np.isfinite(coords).all()
    z[ask] = coords
    y = train_labels(ids, t)
    assert (y[held] == -1).all()
    results = []
    stats = []
    for suffix in ("", "_reversed"):
        # Replay the allocation draws before permuting the calibration labels.
        rng = np.random.default_rng(441)
        donors = ranks.representatives(anchor, g, rng)
        pool = t[~np.isin(g[t], g[anchor])]
        cal, fit = np.array_split(rng.permutation(ranks.representatives(pool, g, rng)), 2)
        if suffix:
            cal, fit = fit, cal
        roles = np.r_[donors, cal, fit]
        assert len(roles) == len(np.unique(g[roles])) and np.isin(roles, t).all()
        source = ranks.OUT / f"{tag}{suffix}.npz"
        with np.load(source) as old:
            assert old["geometry"].item() == ranks.sha256(geom)
            for name, rows in (("donors", donors), ("calibration", cal), ("readout", fit), ("ids", q)):
                equal(old[name], ids[rows])
            equal(old["q"], q)
            reference = np.stack([old["real"], old["control"]])
        query = np.r_[fit, held]
        spacing, offset = ranks.spacing(z, donors, y, np.r_[cal, query])
        real = y[cal]
        control = real.copy()
        for state in np.unique(states[cal]):
            active = states[cal] == state
            control[active] = rng.permutation(real[active])
        forecasts = []
        for labels in (real, control):
            x = ranks.rank_features(
                spacing[: len(cal)], spacing[len(cal) :], labels, states[cal], states[query]
            )
            forecasts.append(ranks.readout(x, offset[len(cal) :], y[fit], len(fit)))
        p = np.stack(forecasts)
        assert ((p > 0) & (p < 1)).all()
        reproduced = p[:, : len(q)]
        np.testing.assert_allclose(reproduced, reference, atol=1e-10, rtol=0)
        equal(reproduced >= 0.5, reference >= 0.5)
        stats.append(
            dict(
                source=ranks.sha256(source),
                donors=len(donors),
                calibration=len(cal),
                readout=len(fit),
                max_error=np.max(abs(reproduced - reference), axis=1).tolist(),
            )
        )
        results.append(p[:, len(q) :])
    return np.stack(results), stats


def run():
    ids, g, states = roster()
    report = []
    covered = []
    for k, size in enumerate(SIZES):
        plan = CACHE / f"plan{k}.npz"
        tab = CACHE / f"tab{k}.npz"
        with np.load(plan) as a, np.load(tab) as b:
            equal(a["ids"], ids)
            equal(a["g"], g)
            t, q, ask = a["t"], a["q"], a["ask"]
            assert len(ask) == size
            equal(b["ask"], ask)
            equal(b["ids"], ids[ask])
            coords = b["coords"]
        p, stats = replay(k, ids, g, states, t, q, ask, coords)
        dest = CACHE / f"conf{k}.npz"
        packet = dict(ask=ask, ids=ids[ask], real=p[:, 0], control=p[:, 1])
        if not dest.exists():
            np.savez_compressed(dest, **packet)
        with np.load(dest) as fresh:
            for key, value in packet.items():
                equal(fresh[key], value)
        covered.extend(ask)
        report.append(
            dict(
                fold=k,
                checked=len(q),
                added=size,
                plan=ranks.sha256(plan),
                tab=ranks.sha256(tab),
                directions=stats,
                sha256=ranks.sha256(dest),
            )
        )
        print(k, len(q), size, [v["max_error"] for v in stats], flush=True)
    assert len(set(covered)) == sum(SIZES) and len(np.unique(g[covered])) == ORDERS
    record = dict(
        protocol=PROTOCOL,
        direction_order=["original", "reversed"],
        error_order=["real", "control"],
        checked=sum(v["checked"] for v in report),
        added=len(covered),
        orders=ORDERS,
        folds=report,
    )
    REPORT.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
