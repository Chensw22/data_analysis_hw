"""Verify the original Mitra forecasts when extending each held query to all known orders."""

import hashlib
import json
import time
import numpy as np
import pandas as pd
from experiments.local_d15 import mitra_folds as mf

PROTOCOL = "8314df45"
OUT = mf.ART / "local_d15" / PROTOCOL
REPORT = mf.ROOT / "reports/local_d15"
equal = np.testing.assert_array_equal


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plans(ids):
    groups = ids.astype("U4")
    all_rows = []
    all_groups = []
    for k, count in enumerate((46, 35, 40, 39, 1)):
        path = mf.ART / "tabicl_hierarchical_regions_d04" / f"fold{k}_geometry.npz"
        source = mf.ART / "causilo_full_d02" / f"fold{k}.npz"
        with np.load(path) as z, np.load(source) as a:
            t, q = z["train"], z["q"]
            equal(t, a["train"])
            full = pd.Index(ids).get_indexer(a["ids"])
            assert (full < 0).sum() == (4277 if k == 4 else 0)
            full = full[full >= 0]
        new = np.setdiff1d(full, q)
        assert len(new) == count
        u = np.r_[q, new]
        equal(np.sort(u), np.sort(full))
        assert not np.intersect1d(groups[t], groups[u]).size
        all_rows.extend(u)
        all_groups.extend(np.unique(groups[u]))
        yield k, t, q, new
    equal(np.sort(all_rows), np.arange(8693))
    assert len(set(all_groups)) == len(all_groups) == 6217


def extended(k, ids, y, t, q, new):
    old = mf.forecasts(k, ids, t, q, y[t])
    dest = OUT / f"fold{k}.npz"
    with np.load(dest) as z:
        equal(z["ids"], ids[new])
        equal(z["source"], sha(mf.OUT / f"fold{k}.npz"))
        equal(z["protocol"], PROTOCOL)
        p = z["p"]
        assert len(p) == len(new) and ((p >= 0) & (p <= 1)).all()
        return np.r_[old, p], dict(
            k=k,
            original=len(q),
            extra=len(p),
            max_error=float(z["err"]),
            flips=int(z["flips"]),
            sha256=sha(dest),
        )


def run():
    import mitra_counts_fixed15_online_first as counts
    from full_roster_mitra_validation_n23 import fit
    import torch

    counts.verify_reference()
    assert torch.backends.mps.is_available() and counts.base.WEIGHT_SHA == mf.SHA
    assert counts.STEPS == 15 and counts.SEED == 20261112
    torch.set_num_threads(4)
    torch.mps.set_per_process_memory_fraction(0.65)
    roster = counts.load_roster()
    train = pd.read_csv(mf.ROOT / "data/official/train.csv", usecols=["PassengerId", "Transported"])
    ids = train.PassengerId.to_numpy(str)
    y = train.Transported.to_numpy(int)
    equal(roster.passenger_ids.iloc[: len(y)], ids)
    partitions = list(plans(ids))
    OUT.mkdir(exist_ok=True)
    stats = []
    for k, t, q, new in partitions:
        dest = OUT / f"fold{k}.npz"
        if not dest.exists():
            old = mf.forecasts(k, ids, t, q, y[t])
            start = time.monotonic()
            print("Training", k, len(t), len(q), len(new), flush=True)
            p = fit(roster, t, np.r_[q, new], y[t], counts)
            assert len(p) == len(q) + len(new)
            err = float(np.max(np.abs(old - p[: len(q)])))
            flips = int(np.sum((old >= 0.5) != (p[: len(q)] >= 0.5)))
            print(
                "Seconds, max difference, decisions",
                round(time.monotonic() - start, 2),
                err,
                flips,
                flush=True,
            )
            assert flips == 0 and err < 0.0005
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                protocol=PROTOCOL,
                source=sha(mf.OUT / dest.name),
                ids=ids[new],
                p=p[len(q) :],
                err=err,
                flips=flips,
            )
            tmp.replace(dest)
            equal(extended(k, ids, y, t, q, new)[0][len(q) :], p[len(q) :])
        _, info = extended(k, ids, y, t, q, new)
        stats.append(info)
    report = dict(
        protocol=PROTOCOL,
        weight=mf.SHA,
        folds=stats,
        orders=6217,
        passengers=len(ids),
        cached_bytes=sum((OUT / f"fold{k}.npz").stat().st_size for k in range(5)),
        limits="Restored only the fold-specific Mitra model, not the actual downstream ballot or the final leaderboard model.",
    )
    (REPORT / "mitra_extend.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["cached_bytes"], flush=True)


if __name__ == "__main__":
    run()
