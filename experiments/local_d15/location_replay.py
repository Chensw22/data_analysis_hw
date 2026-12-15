"""Replay the nonpayer position update on earlier folds and compare the official decisions."""

import json
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import integrated_location as loc
from experiments.local_d15.proper_scores import rb, cv, po, references

PROTOCOL = "7ef4f48e"
ARM = loc.NAMES.index("nonpayer")


def audit(args, data, folds, panels, base, record):
    _, y, g, _ = args
    n = len(y)
    stats = record["order"]["nonpayer"]
    fits = []
    changes = []
    for j, (key, f, r) in enumerate(zip(panels, folds, base, strict=True)):
        splits = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f)]
        pred, coef = loc.panel(data, y, g, r, splits)
        cv.equal(coef, record["coefs"][key])
        fits.extend(t for t, _ in splits)
        fix = ((pred[ARM] >= 0.5) == y).astype(int) - ((r >= 0.5) == y)
        cv.equal([(fix == a).sum() for a in (1, -1)], [stats[k][j] for k in ("fixed", "harmed")])
        changes.append(fix)
    delta = np.stack(changes)
    touched = np.abs(delta).sum(0)
    orders, inv = np.unique(g[:n], return_inverse=True)
    by_order = np.bincount(inv, weights=delta.mean(0))
    assert len(by_order) == len(orders)
    ans = dict(
        after=(((base >= 0.5) == y).sum(1) + delta.sum(1)).tolist(),
        net=delta.sum(1).tolist(),
        repeats=np.bincount(touched, minlength=10)[1:].tolist(),
        unique=int((touched > 0).sum()),
        orders=len(np.unique(g[:n][touched > 0])),
        mean=float(by_order.sum()),
        best_order=float(by_order.max()),
        after_removing_best=float(by_order.sum() - by_order.max()),
    )
    return ans, fits


def historic(args, data, ref):
    _, y, g, ids = args
    _, _, f, _ = rb.load(args)
    splits = []
    for k, t, q, extra in rb.me.plans(ids[: len(y)]):
        query = np.sort(np.r_[q, extra])
        cv.equal(np.flatnonzero(f == k), query)
        splits.append((t, query))
    pred, _ = loc.panel(data, y, g, ref, splits)
    after = pred[ARM]
    stats = po.paired(y, slice(None), ref, after)
    cv.equal(stats["before"], rb.report("route_europa")["historical"]["after"])
    stats["by_fold"] = [po.paired(y, q, ref, after) for _, q in splits]
    cv.equal(stats["net"], sum(s["net"] for s in stats["by_fold"]))
    return stats, [t for t, _ in splits]


def roster(args, data, ref, fits, record):
    _, y, g, ids = args
    n = len(y)
    X, lookup, group, known, eligible, w, _ = data
    target = np.flatnonzero(eligible[n:] & (group[n:] % 2 == 0))
    pred, coefs = loc.panel(data, y, g, ref, [(np.arange(n), np.arange(len(ref)))], n)
    cv.equal(coefs, record["coefs"]["full"])
    baseline = ref >= 0.5
    proposed = pred[ARM] >= 0.5
    change = baseline != proposed
    cv.equal([change.sum(), proposed[change].sum()], [3, 0])

    # Independent inversion by scalar root finding on the probability scale.
    def replay(t):
        assert t.max() < n and not np.intersect1d(g[t], g[n:]).size
        idx = t[known[t]]
        beta = loc.po.estimate(X[idx], y[idx])
        effect = lookup @ beta[-3:]
        result = ref.copy()
        for j in target:
            i = j + n
            pool = known & (group == group[i]) & (g != g[i])
            distance = effect[group[i]] * (w[pool] - w[i])

            def error(q):
                return expit(q + distance).mean() - ref[j]

            result[j] = expit(brentq(error, -70.0, 70.0, xtol=1.0e-13))
        return result

    np.testing.assert_allclose(replay(np.arange(n)), pred[ARM], atol=1e-11, rtol=0)
    repeated = np.stack([replay(t) for t in fits])
    still = (repeated >= 0.5) == proposed
    stable = change & still.all(0)
    names, inc = rb.fr.four_choice.scored()
    cv.equal(names, ids[n:])
    cases = {"59879182": inc >= 0.5}
    hashes = {}
    for key, size in (("extended_full", 75), ("personal_party", 145)):
        entry = rb.report(key)["packet"]
        path = rb.ev.ROOT / entry["file"]
        hashes[key] = rb.me.sha(path)
        assert hashes[key] == entry["sha256"]
        frame = pd.read_csv(path)
        cv.equal(frame.PassengerId, names)
        cases[key] = frame.Transported.to_numpy(bool)
        cv.equal((cases[key] != cases["59879182"]).sum(), size)
    uncovered = change & np.stack([a != proposed for a in cases.values()]).all(0)
    return dict(
        fits=len(fits),
        old=ref[change].round(6).tolist(),
        new=pred[ARM, change].round(6).tolist(),
        confirmed=still[:, change].sum(0).tolist(),
        lowest=repeated[:, change].min(0).round(6).tolist(),
        highest=repeated[:, change].max(0).round(6).tolist(),
        hashes=hashes,
        already={k: int((a[change] == proposed[change]).sum()) for k, a in cases.items()},
        remaining=int(uncovered.sum()),
        stable_remaining=int((uncovered & stable).sum()),
    )


def run():
    args, panels, folds, base, _, _, sources = references()
    x, y, g, ids = args
    record = rb.report("integrated_location")
    assert record["protocol"] == loc.PROTOCOL and record["sources"] == sources
    data = loc.design(x, g, ids, len(y))
    dev, fits = audit(args, data, folds, panels, base, record)
    r = rb.report("route_europa")
    assert r["sha256"] == sources["route_europa"]
    with np.load(rb.ev.ROOT / r["cache"]) as z:
        cv.equal(z["ids"], ids)
        hist, extra = historic(args, data, z["historical"])
        live = roster(args, data, z["full"], fits + extra, record)
    screen = hist["net"] > 0 and hist["log_gain"] > 0 and all(s["net"] >= 0 for s in hist["by_fold"])
    screen = bool(screen and dev["after_removing_best"] > 1e-10 and live["stable_remaining"] > 0)
    outcomes = record["unanimous"]
    v, old = outcomes["nonpayer"], outcomes["baseline"]
    criteria = dict(
        all_positive=min(dev["net"]) > 0 and min(record["order"]["nonpayer"]["by_split_log_gain"]) > 0,
        lower_positive=all(
            record[group]["nonpayer"][key][1] > 0
            for group in ("order", "block")
            for key in ("net", "log_gain")
        ),
        common=sum(v["repaired"]) > sum(old["repaired"]) and sum(v["broken"]) <= sum(old["broken"]),
        changed=len(live["confirmed"]) > 0,
    )
    report = dict(
        protocol=PROTOCOL,
        sources=sources,
        panels=panels,
        dev=dev,
        historical=hist,
        formal=live,
        original_criteria=criteria,
        followup=screen,
        advance=bool(all(criteria.values()) and screen),
        limits="Selected after reviewing the development partitions. Only slope estimates vary on the formal roster. No new upload.",
    )
    print(dev, hist, live, flush=True)
    (cv.REPORT / "location_replay.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
