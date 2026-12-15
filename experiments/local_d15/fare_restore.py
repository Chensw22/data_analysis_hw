"""Reproduce the test-only 2026-11-26 expense contrast and build order-isolated analogues."""

import gc
import json
import resource
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import mitra_extend as me

PROTOCOL = "801eff6e"
NAME = "proposal_n26_champion_fare_six"
FILE = me.mf.ART / NAME / "scores.npz"
OUT = me.OUT.parent / PROTOCOL
REPORT = me.REPORT / "fare_restore.json"
equal = me.equal


def record():
    info = json.loads((me.mf.ROOT / "reports" / NAME / "manifest.json").read_text())
    assert me.sha(FILE) == info["model_sha256"]
    return info


def visible(frame, groups):
    import price_implied_deck_n26 as price
    from scipy.ndimage import gaussian_filter1d
    from sklearn.model_selection import GroupKFold

    assert "Name" not in frame and "Transported" not in frame
    bills = frame[price.FEES]
    count = (bills > 0).sum(axis=1).to_numpy(int)
    cost = 2 * bills.sum(axis=1).to_numpy(int) + count
    active = bills.notna().all(axis=1).to_numpy() & (count > 0)
    origin = frame.HomePlanet.fillna("?").to_numpy()
    deck = pd.Index(price.DECKS).get_indexer(frame.Cabin.str.split("/").str[0])
    result = np.full((len(frame), len(price.DECKS)), 1.0 / len(price.DECKS))
    for t, q in GroupKFold(5, shuffle=True, random_state=9664).split(frame, groups=groups):
        assert not np.intersect1d(groups[t], groups[q]).size
        known = t[active[t] & (deck[t] >= 0)]
        for planet in np.unique(origin[q]):
            ask = q[(origin[q] == planet) & active[q]]
            bank = known[origin[known] == planet]
            if len(bank) < 25:
                bank = known
            for d in range(len(price.DECKS)):
                i = bank[deck[bank] == d]
                h = np.bincount(cost[i], minlength=int(cost.max() + 136)).astype(float)
                wide = gaussian_filter1d(h, 42, mode="constant") + 0.00002 * (1 + len(i))
                sharp = gaussian_filter1d(h, 2.4, mode="constant")
                result[ask, d] = 0.78 * sharp[cost[ask]] + 0.22 * wide[cost[ask]]
            result[ask] /= result[ask].sum(axis=1, keepdims=True)
    with np.load(price.OUT / "deck_estimates.npz") as z:
        for k, col in dict(cost=cost, label=deck, eligible=active, passenger=frame.PassengerId).items():
            equal(z[k], col)
        np.testing.assert_allclose(z["fine"], result, atol=1e-12, rtol=0)
    return price.build_features(frame, groups), active


def cached(k, ids, t, q, labels):
    path = OUT / f"fold{k}.npz"
    with np.load(path) as z:
        for key, value in dict(ids=ids[q], query=q, train=t, labels=labels, protocol=PROTOCOL).items():
            equal(z[key], value)
        p = z["p"]
        assert p.shape == (2, len(q)) and ((p >= 0) & (p <= 1)).all()
        return p, dict(fold=k, train=len(t), query=len(q), sha256=me.sha(path), bytes=path.stat().st_size)


def run():
    import torch
    from tabicl_routed_context_n23 import DIGEST, WEIGHT, infer

    torch.set_num_threads(2)
    reference = record()
    assert me.sha(WEIGHT) == DIGEST
    root = me.mf.ROOT / "data/official"
    train = pd.read_csv(root / "train.csv", usecols=lambda c: c != "Name")
    y = train.pop("Transported").to_numpy(bool)
    test = pd.read_csv(root / "test.csv", usecols=lambda c: c != "Name")
    frame = pd.concat([train, test], ignore_index=True)
    ids = frame.PassengerId.to_numpy(str)
    groups = ids.astype("U4")
    n = len(y)
    features, active = visible(frame, groups)

    def pair(t, q):
        assert not np.intersect1d(groups[t], groups[q]).size
        # Give the classifier only labels belonging to this training partition.
        labels = np.zeros(n, bool)
        labels[t] = y[t]
        rows = []
        for name in ("raw", "fine"):
            start = time.monotonic()
            rows.append(infer(features[name], labels, t, q, 5583))
            gc.collect()
            print(name, len(t), len(q), round(time.monotonic() - start, 2), "sec", peak(), "MiB", flush=True)
        return np.stack(rows)

    q = np.arange(n, len(ids))
    with np.load(FILE) as z:
        equal(z["passenger"], ids[q])
        equal(z["eligible"], active[q])
        original = np.stack([z["raw"], z["fine"]])
    full = pair(np.arange(n), q)
    gaps = np.max(abs(original - full), axis=1)
    print("full replay max errors", gaps, flush=True)
    equal(original >= 0.5, full >= 0.5)
    np.testing.assert_allclose(original, full, rtol=0, atol=3.0e-5)
    OUT.mkdir(exist_ok=True)
    checks = []
    for k, t, q, _ in me.plans(ids[:n]):
        path = OUT / f"fold{k}.npz"
        if not path.exists():
            prob = pair(t, q)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, ids=ids[q], train=t, query=q, labels=y[t], p=prob, protocol=PROTOCOL)
            tmp.replace(path)
        p, info = cached(k, ids, t, q, y[t])
        info.update(
            eligible=int(active[q].sum()),
            disagreements=int(((p[0] >= 0.5) != (p[1] >= 0.5))[active[q]].sum()),
        )
        checks.append(info)
        print(info, flush=True)
    equal(sum(c["query"] for c in checks), 8532)
    report = dict(
        protocol=PROTOCOL,
        checkpoint=DIGEST,
        test_sha=reference["model_sha256"],
        folds=checks,
        visible=len(ids),
        test_max_errors=gaps.tolist(),
        test_class_changes=0,
        peak_mib=peak(),
        cache_bytes=sum(c["bytes"] for c in checks),
    )
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def peak():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
