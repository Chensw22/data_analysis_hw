"""Use a fitted location shift as a training baseline and audit the previous transfer."""

import json
import numpy as np
from catboost import CatBoostClassifier, Pool
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import conditional_position as cp
from experiments.local_d15.conditional_position import cv, trees, loc, po

PROTOCOL = "78d43824"
NAMES = ("offset", "offset_flip", "integral_flip", "both_flip")


def train(design, geometry, y, g, f):
    X, lookup, group, known, _, w, _ = geometry
    out = np.full(len(y), np.nan)
    for k in np.unique(f):
        t, q = np.flatnonzero(f != k), np.flatnonzero(f == k)
        assert not np.intersect1d(g[t], g[q]).size
        a = t[known[t]]
        beta = loc.po.estimate(X[a], y[a])
        slopes = lookup @ beta[-3:]
        means = np.bincount(group[a], weights=w[a]) / np.bincount(group[a])
        offset = np.where(known, slopes[group] * (w - means[group]), 0.0)
        np.testing.assert_allclose(np.bincount(group[a], weights=offset[a]), 0, atol=1e-8)
        model = CatBoostClassifier(
            iterations=235,
            depth=6,
            learning_rate=0.065,
            l2_leaf_reg=5,
            random_seed=1401,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(design[t], y[t], baseline=offset[t])
        score = trees.prediction(model, design[q]) + offset[q]
        if k == 0:
            pool = Pool(design[q], baseline=offset[q], thread_count=2)
            np.testing.assert_allclose(trees.prediction(model, pool), score, rtol=0, atol=4e-7)
        out[q] = expit(score)
    assert ((out > 0) & (out < 1)).all()
    return out


def audit(y, eligible, ref, original, integral, transfer):
    flip = eligible & ((original >= 0.5) != (integral >= 0.5))
    covered = (ref >= 0.5) == (integral >= 0.5)
    report = {}
    for name, m in (("covered", flip & covered), ("remaining", flip & ~covered)):
        report[name] = po.paired(y, m, original, integral)
    changed = (ref >= 0.5) != (transfer >= 0.5)
    assert not (flip & covered & changed).any()
    for name, m in (("activated", changed & flip), ("other", changed & ~flip)):
        report[name] = po.paired(y, m, ref, transfer)
    for a, b, prior, after in (
        ("covered", "remaining", original, integral),
        ("activated", "other", ref, transfer),
    ):
        full = po.paired(y, eligible, prior, after)
        for key in ("fixed", "harmed", "net"):
            cv.equal(report[a][key] + report[b][key], full[key])
    return report


def run():
    args, panels, folds, current, _, _, sources = loc.ps.references()
    x, y, g, ids = args
    n = len(y)
    design = cp.designs(x, g, ids)
    geometry = loc.design(x, g, ids, n)
    deck = x.Deck.fillna("").to_numpy()[:n]
    valid = geometry[3][:n]
    previous = loc.ps.rb.report("conditional_position")
    assert sources == previous["sources"] and previous["protocol"] == cp.PROTOCOL
    parts = []
    stats = {}
    for name, f, ref in zip(panels, folds, current, strict=True):
        old, details, original, integral = cp.panel(design, y, g, geometry, f, ref, deck, components=True)
        assert details == previous["native"][name]
        assert po.paired(y, slice(None), ref, old[0]) == previous["primary"][name]
        info = audit(y, valid, ref, original, integral, old[0])
        new = train(design[0], geometry, y, g, f)
        info.update(full=po.paired(y, valid, original, new), integral=po.paired(y, valid, integral, new))
        stats[name] = info
        offset_flip = valid & ((new >= 0.5) != (original >= 0.5))
        previous_flip = valid & ((integral >= 0.5) != (original >= 0.5))
        out = np.tile(ref, (len(NAMES), 1))
        out[0, valid] = expit(logit(ref[valid]) + 0.25 * (logit(new[valid]) - logit(original[valid])))
        out[1, offset_flip] = out[0, offset_flip]
        out[2, previous_flip] = old[0, previous_flip]
        both = offset_flip & previous_flip
        out[3, both] = expit(0.5 * (logit(out[0, both]) + logit(old[0, both])))
        assert ((out > 0) & (out < 1)).all()
        parts.append((ref, out))
        print(name, info["integral"], po.paired(y, valid, ref, out[0]), flush=True)
    result = loc.ps.evaluate(args, folds, panels, parts, NAMES)
    net = {k: sum(s[k]["net"] for s in stats.values()) for k in next(iter(stats.values()))}
    ok = net["integral"] > 0 and sum(s["integral"]["log_gain"] for s in stats.values()) > 0
    result.update(
        protocol=PROTOCOL,
        panels=panels,
        sources=sources,
        methods=NAMES,
        attribution=stats,
        native=ok,
        advance=bool(result["advance"] and ok),
        totals=net,
        limits="Counts across partitions include repeated people. Earlier conditional position results were inspected before this test.",
    )
    print(net, flush=True)
    (cv.REPORT / "position_offset.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
