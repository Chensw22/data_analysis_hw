"""Reconstruct registered cabins after hiding the three cabin fields together."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.cabin_slot_matching_d04 import joint
from experiments.local_d15 import origin_restore as origin
from experiments.local_d15.origin_restore import cv, trees

PROTOCOL = "39585a3f"
RESTRICTED = "2956a438"
OUT = Path(joint.ROOT) / "artifacts" / "local_d15" / PROTOCOL
CACHE = OUT / "positions.npz"
SEED = 20270315
NAMES = ("new", "macro")


def splits(g, n):
    return (cv.b.partition(g, n, seed=cv.SEED), cv.b.partition(g, n, macro=True))


def fields():
    parts = [
        pd.read_csv(
            joint.ROOT / f"data/official/{tag}.csv",
            usecols=["PassengerId", "HomePlanet", "Cabin", *trees.FEES],
        )
        for tag in ("train", "test")
    ]
    n = len(parts[0])
    frame = pd.concat(parts, ignore_index=True)
    ids = frame.PassengerId.to_numpy(str)
    g = frame.PassengerId.str[:4].to_numpy(int)
    _, home, _ = origin.planets(frame, g, ids)
    special = home.eq("Earth").fillna(False) & (frame[trees.FEES].sum(axis=1) == 0)
    level = frame.Cabin.str[0]
    cross = level.notna() & (level.groupby(g).transform("nunique") > 1) & special
    assert level[cross].eq("G").all()
    print("cross-deck", cross[:n].sum(), cross[n:].sum(), flush=True)
    j = np.argsort(ids)
    ordered = frame.iloc[j][["PassengerId", "HomePlanet", "Cabin"]].reset_index(drop=True)
    alt = ordered.assign(HomePlanet=home.iloc[j].to_numpy())
    return ids, g, n, ordered, alt, special.to_numpy(bool)[j]


def reconstruct(frame, flag, ids):
    result, _, _ = joint.complete(frame, True, share_outside_g=flag)
    exact = result[result.exact].set_index("PassengerId")
    values = exact.Deck + "/" + exact.CabinNumber.astype(str) + "/" + exact.Side
    return values.reindex(ids).fillna("").to_numpy(str)


def previous(frame, train_ids):
    # Rebuild both earlier masking selections without using outcomes.
    known = np.flatnonzero(frame.Cabin.notna())
    first = np.random.default_rng(441).permutation(known)[:1250]
    pool = np.setdiff1d(known, first)
    pool = pool[np.isin(frame.PassengerId.to_numpy()[pool], train_ids)]
    second = np.random.default_rng(20261218).permutation(pool)[:1000]
    return np.isin(train_ids, frame.PassengerId.to_numpy()[np.r_[first, second]])


def run():
    ids, g, n, frame, alt, flag = fields()
    order = pd.Index(frame.PassengerId).get_indexer(ids)
    cv.equal(frame.PassengerId.to_numpy()[order], ids)
    original = frame.Cabin.fillna("").to_numpy(str)[order]
    visible = original[:n] != ""
    prior = previous(frame, ids[:n])
    procedures = ((frame, None), (alt, flag))
    actual = np.stack([reconstruct(d, f, ids) for d, f in procedures])
    counts = (actual != "").sum(1)
    cv.equal(counts, [234, 251])
    fixed = actual[0] != ""
    cv.equal(actual[0, fixed], actual[1, fixed])
    assert not (fixed & (original != "")).any()
    print("actual", counts, flush=True)
    folds = np.stack(splits(g, n))
    stats = {}
    results = []
    for name, fold in zip(NAMES, folds, strict=True):
        covered = np.zeros(n, bool)
        rng = np.random.default_rng(SEED)
        pred = np.full((2, n), "", dtype=original.dtype)
        batches = 0
        for k in np.unique(fold):
            pool = rng.permutation(np.flatnonzero((fold == k) & visible))
            for j in range(0, len(pool), 128):
                batch = pool[j : j + 128]
                assert not covered[batch].any()
                for h, (data, mask) in enumerate(procedures):
                    blank = data.copy()
                    blank.loc[order[batch], "Cabin"] = pd.NA
                    pred[h, batch] = reconstruct(blank, mask, ids[batch])
                covered[batch] = True
                batches += 1
            print(name, k, batches, (pred != "").sum(1), flush=True)
        cv.equal(covered, visible)
        exact = pred != ""
        bad = exact & (pred != original[:n])

        def summarize(m):
            return dict(
                masked=int(m.sum()),
                emitted=exact[:, m].sum(1).tolist(),
                errors=bad[:, m].sum(1).tolist(),
                extra=int((exact[1, m] & ~exact[0, m]).sum()),
            )

        stats[name] = dict(batches=batches, all=summarize(visible), new=summarize(visible & ~prior))
        assert not bad[0].any()
        assert not (exact[0] & ~exact[1]).any()
        results.append(pred)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, ids=ids, folds=folds, actual=actual, masked=np.stack(results), previous=prior)
    report = dict(
        protocol=PROTOCOL,
        restricted=RESTRICTED,
        seed=SEED,
        panels=NAMES,
        simulated=stats,
        real=counts.tolist(),
        coverage=[(actual[:, :n] != "").sum(1).tolist(), (actual[:, n:] != "").sum(1).tolist()],
        cache=str(CACHE.relative_to(joint.ROOT)),
        sha256=cv.b.sha256(CACHE),
        allow_restricted=not any(d["all"]["errors"][1] for d in stats.values()),
        limits="The two masks contain the same people. Recovery assumes an ordered complete manifest. No outcome fields read.",
    )
    print(stats, flush=True)
    (cv.REPORT / "cabin_masks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
