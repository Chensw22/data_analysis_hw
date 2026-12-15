"""Choose whether to apply a floor on two disjoint calibration samples outside each query block."""

from itertools import combinations, product
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import regional_floor as rf

ub, cv, ps, rb = rf.ub, rf.cv, rf.ps, rf.rb
PROTOCOL = "f467838f"
KEYS = ("third", "repeat", "new", "macro")
NAMES = ("paired", "first", "second")


def paired(y, g, cell, f, base, high, a, b):
    selected = np.zeros((3, len(y)), bool)
    seen = np.zeros(len(y), int)
    records = []
    for u, v in product(range(3), repeat=2):
        left, right = f[a] == u, f[b] == v
        q = left & right
        seen[q] += 1
        assert q.any()
        scores = []
        total = []
        for k, held in ((a, left), (b, right)):
            eligible = held & ~q
            fit = ~held
            assert not np.intersect1d(g[fit], g[q | eligible]).size
            assert not np.intersect1d(g[eligible], g[q]).size
            crossed = eligible & (base[k] < 0.5) & (high[k] >= 0.5)
            idx = cell[crossed]
            assert (idx < 3).all()
            gain = 2 * y[crossed].astype(int) - 1
            total.append(np.bincount(idx, minlength=3))
            scores.append(np.bincount(idx, weights=gain, minlength=3).astype(int))
        net = np.stack([sum(scores), *scores])
        for row, t in enumerate(net):
            selected[row, q] = np.isin(cell[q], np.flatnonzero(t > 0))
        records.append(
            dict(
                query=int(q.sum()),
                eligible=int((left ^ right).sum()),
                crosses=sum(total).tolist(),
                net=net[0].tolist(),
                chosen=np.flatnonzero(net[0] > 0).tolist(),
            )
        )
    cv.equal(seen, 1)
    out = np.where(selected[:, None, :], high, base)
    return [(ref, p) for ref, p in zip(base, out.transpose(1, 0, 2), strict=True)], records


def evaluate(args, cell, names, folds, base, high):
    _, y, g, _ = args
    n = len(y)
    results = {}
    for first, second in combinations(KEYS, 2):
        a, b = names.index(first), names.index(second)
        parts, rec = paired(y, g[:n], cell[:n], folds, base, high, a, b)
        detail = [ps.po.paired(y, slice(None), r, p[0]) for r, p in parts]
        gain = [s["net"] for s in detail]
        key = first + "_" + second
        results[key] = dict(
            net=gain, log_gain=[s["log_gain"] for s in detail], chosen=[v["chosen"] for v in rec]
        )
        if (first, second) == KEYS[:2]:
            main = ps.evaluate(args, folds, names, parts, NAMES)
            main["blocks"] = rec
            main["repeated"] = ub.jc.repeated(y, g, parts)
        print(key, gain, flush=True)
    main["pairs"] = results
    main["advance"] &= all(min(sum(s["net"]), sum(s["log_gain"])) > 0 for s in results.values())
    return main


def consensus(args, z, cell):
    _, y, g, ids = args
    n = len(y)
    rows = z["rows"]
    below, _, _, _ = rf.updated(z["base"], z["full"], rows, cell)
    request = np.zeros(len(g), bool)
    request[rows] = np.all(z["full"][:, 0] >= 0.5, axis=0) & (cell[rows] == 1)
    issue = request & ~z["views"].any(0)
    best, lock = z["best"], z["locked"]
    info = rb.report("location_veto")["packet"]
    path = rb.ev.ROOT / info["file"]
    assert rb.me.sha(path) == info["sha256"]
    candidate = pd.read_csv(path)
    cv.equal(ids[n:], candidate.PassengerId)
    backup = candidate.Transported.to_numpy(bool)
    stats = {}
    for name, mask in (
        ("agreement", issue),
        ("both_yes", issue & (below >= 0.5).all(0)),
        ("both_no", issue & (below < 0.5).all(0)),
    ):
        gain, r = rf.jd.paired(z["fold"], y, z["views"][0, :n], np.ones(n, bool), mask[:n] & ~z["blocked"])
        cv.equal(
            gain, rf.jd.paired(z["fold"], y, z["views"][1, :n], np.ones(n, bool), mask[:n] & ~z["blocked"])[0]
        )
        r["orders"] = rf.jd.interval(g[:n], gain)
        r["block"] = rf.jd.interval((g[:n] - 1) // 128, gain)
        pred = best | (mask[n:] & ~lock)
        cv.equal(pred[lock], best[lock])
        moved = pred != best
        r["test"] = dict(
            eligible=int(mask[n:].sum()),
            up=int(moved.sum()),
            protected=int((mask[n:] & lock).sum()),
            overlap=int((moved & (backup != best)).sum()),
            distance=int((pred != backup).sum()),
        )
        if name == "agreement":
            passed = min(r["orders"][1], r["block"][1]) > 0 and min(r["by_fold"]) >= 0 and bool(moved.any())
            r["packet"] = rf.jd.kv.archive(
                ids[n:], pred, passed, output=ub.CACHE.parents[1] / PROTOCOL / "supported.csv"
            )
        print(name, r, flush=True)
        stats[name] = r
    return stats


def run():
    args, names, folds, current, *_ = ps.references()
    x, y, g, ids = args
    source = rb.report("upper_bound")["sha256"]
    assert source == rb.me.sha(ub.CACHE)
    with np.load(ub.CACHE) as data:
        z = dict(data)
    cv.equal(ids, z["ids"])
    cv.equal(folds, z["folds"])
    cv.equal(current, z["panels"][0])
    _, index, inv = np.unique(g[: len(y)], return_index=True, return_inverse=True)
    cv.equal(folds[:, index][:, inv], folds)
    cell = cv.at.profiles(x, g)[0]
    base, high, _, _ = rf.updated(z["panels"], z["dev"], z["paid"], cell[: len(y)])
    result = {
        k: evaluate(args, cell, names, folds, b, h) for k, b, h in zip(ub.MODELS, base, high, strict=True)
    }
    report = dict(
        protocol=PROTOCOL,
        source=source,
        names=names,
        methods=NAMES,
        metrics=result,
        transfer=consensus(args, z, cell),
        limits="Uses shared development outcomes. Each query block and calibration blocks are disjoint. Its two fold models need not be independent. Prior fixed-group gains were already known.",
    )
    (cv.REPORT / "paired_floor.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
