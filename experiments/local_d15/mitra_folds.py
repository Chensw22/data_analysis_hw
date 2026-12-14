"""Recreate the v96 vote using only the five historical training partitions."""

from pathlib import Path
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
PROTOCOL = "4bdac644"
OUT = ART / "local_d15" / PROTOCOL
SHA = "5ffab0e2cf52f61c5b7c7eb1e8542996736d1023a0212190cc09abc2119a1e09"
equal = np.testing.assert_array_equal


def forecasts(k, ids, t, q, labels):
    with np.load(OUT / f"fold{k}.npz") as z:
        for key, val in dict(
            rows=q, train=t, passengers=ids[q], training_labels=labels, steps=15, seed=20261112, sha=SHA
        ).items():
            equal(z[key], val)
        p = z["p"]
    assert p.shape == q.shape and np.all((0 <= p) & (p <= 1))
    return p


def run():
    import mitra_counts_fixed15_online_first as counts
    from full_roster_mitra_validation_n23 import fit
    import torch

    counts.verify_reference()
    assert torch.backends.mps.is_available() and counts.base.WEIGHT_SHA == SHA
    torch.set_num_threads(4)
    torch.mps.set_per_process_memory_fraction(0.65)
    roster = counts.load_roster()
    train = pd.read_csv(ROOT / "data/official/train.csv", usecols=["PassengerId", "Transported"])
    ids = train.PassengerId.to_numpy(str)
    y = train.Transported.to_numpy(int)
    equal(roster.passenger_ids.iloc[: len(train)], ids)
    groups = train.PassengerId.str.split("_").str[0].to_numpy()
    OUT.mkdir(exist_ok=True)
    held = []
    for k in range(5):
        path = OUT / f"fold{k}.npz"
        with np.load(ART / f"tabicl_hierarchical_regions_d04/fold{k}_geometry.npz") as z:
            t, q = z["train"], z["q"]
        assert min(t.min(), q.min()) >= 0 and max(t.max(), q.max()) < len(train)
        assert not np.intersect1d(groups[t], groups[q]).size
        held.extend(q)
        if not path.exists():
            start = time.monotonic()
            print("Training", k, len(t), len(q), flush=True)
            p = fit(roster, t, q, y[t], counts)
            assert p.shape == q.shape and np.all((0 <= p) & (p <= 1))
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                rows=q,
                train=t,
                passengers=ids[q],
                training_labels=y[t],
                p=p,
                steps=counts.STEPS,
                seed=counts.SEED,
                sha=counts.base.WEIGHT_SHA,
            )
            tmp.replace(path)
            equal(p, forecasts(k, ids, t, q, y[t]))
            print("Verified", k, round(time.monotonic() - start, 2), "seconds", flush=True)
        else:
            forecasts(k, ids, t, q, y[t])
    assert len(set(held)) == len(held) == 8532


if __name__ == "__main__":
    run()
