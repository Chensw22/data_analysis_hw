"""Replay two disjoint local improvements on unseen bookings in every available partition."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import europa_reversals as er, route_blend as rb
from experiments.local_d15.europa_reversals import ac, ed, po, fr, equal

PROTOCOL = "3a504c7d"
CACHE = rb.me.OUT.parent / PROTOCOL / "combined.npz"


def inputs(args):
    x, y, g, ids = args
    i, h, designs, _ = ed.inputs(args)
    pay, _, arrays = fr.lin.design(x, g, ids)
    opts, checks = rb.rx.rw.variants(x, g, pay, arrays)
    for key in ("random", "block"):
        equal(checks[key]["final"], rb.report("route_within")["details"][key]["final"])
    return i, h, designs, pay, opts[:2]


def combine(base, bills, target, curves):
    active = np.isfinite(bills[0])
    equal(active, np.isfinite(bills[1]))
    assert not active[target].any() and np.isfinite(curves).all()
    changed = er.changed(curves, base[target])[0]
    choice = np.where(changed, curves[1].clip(1e-12, 1 - 1e-12), base[target])
    route = base.copy()
    route[active] += 0.25 * (bills[1, active] - bills[0, active])
    direct = base.copy()
    lower = (4 * base[active] - bills[0, active]) / 3
    assert ((lower > 0) & (lower < 1)).all()
    direct[active] = 0.75 * lower + 0.25 * bills[1, active]
    direct[target] = np.where((curves[0] >= 0.5) != (curves[1] >= 0.5), curves[1], base[target])
    new = route.copy()
    new[target] = choice
    assert ((new > 0) & (new < 1)).all()
    equal(new >= 0.5, direct >= 0.5)
    equal(new != route, np.isin(np.arange(len(new)), target[changed]))
    return route, new


def verify(y, base, route, new, expected, extra):
    correct = np.stack([(p >= 0.5) == y for p in (base, route, new)])
    hit = np.array(
        [np.array([(~a & b).sum(), (a & ~b).sum()]) for a, b in zip(correct[:-1], correct[1:], strict=True)]
    )
    equal(hit, [expected, extra])
    equal(hit.sum(0), [(~correct[0] & correct[2]).sum(), (correct[0] & ~correct[2]).sum()])
    return int(correct[-1].sum())


def multi(args, material):
    x, y, g, ids = args
    n = len(y)
    i, h, designs, pay, opts = material
    yy, gg, p, names, folds, sources = po.load()
    equal(yy, y)
    equal(gg, g[:n])
    prev = rb.report("route_replay")
    equal(names, prev["names"])
    prior = prev["stats"]["all"]["orders"]
    assert sources == prev["sources"]
    details = rb.report("europa_reversals")["details"]
    inv = np.unique(gg, return_inverse=True)[1]
    query = np.flatnonzero((i < n) & (h == 2))
    inside = np.flatnonzero(i < n)
    out = []
    for j, (key, f, ref) in enumerate(zip(names, folds, p, strict=True)):
        fold = f[inv]
        bills = np.stack([rb.rx.dt.ft.update_bill(x, y, g, fold, pay, a) for a in opts])
        pred = ed.panel(i, designs, inside, query, fold, g, y)
        route, new = combine(ref, bills, i[query], pred)
        expected = [prior[m][j] for m in ("fixed", "harmed")]
        count = verify(y, ref, route, new, expected, details[key]["extra"][0])
        print(key, count, flush=True)
        out.append(new)
    alt = np.stack(out)
    summary, passed = rb.rx.comparisons(y, gg, p, alt)
    delta = ((alt >= 0.5) == y).astype(float) - ((p >= 0.5) == y)
    net = np.bincount(inv, weights=delta.mean(0))
    summary["without_best_order"] = float(net.sum() - net.max())
    summary["mean_accuracy"] = float(np.mean((alt >= 0.5) == y))
    summary["remaining_to_98"] = (int(np.ceil(0.98 * n)) - np.asarray(summary["after"])).tolist()
    summary["interval_pass"] = bool(passed)
    parts = [(a, b[None]) for a, b in zip(p[-2:], alt[-2:], strict=True)]
    summary["common"] = ac.unanimous(y, g, ids, folds[-1, inv], parts, ["combined"])["combined"]
    print("scores", summary["after"], summary["net"], summary["mean_accuracy"], flush=True)
    return alt, names, sources, summary


def history(args, material):
    x, y, g, ids = args
    i, h, designs, pay, options = material
    n = len(y)
    sources, base, fold, bill = rb.load(args)
    bills, _, _, key = rb.estimates(args, fold, options)
    equal(key, pay)
    np.testing.assert_allclose(bills[0, n:], bill, rtol=0, atol=1e-10, equal_nan=True)
    query = np.flatnonzero(h == 2)
    target = i[query]
    pred = np.full((4, len(query)), np.nan)

    def fill(t, q):
        tr = np.flatnonzero(np.isin(i, t))
        loc = np.flatnonzero(np.isin(target, q))
        assert not np.intersect1d(g[i[tr]], g[target[loc]]).size and np.isnan(pred[:, loc]).all()
        pred[:, loc] = ed.estimate(designs, tr, query[loc], y[i[tr]])

    for k, t, q, missing in rb.me.plans(ids[:n]):
        fill(t, np.r_[q, missing])
    fill(np.arange(n), np.arange(n, len(g)))
    route, new = combine(base, bills, target, pred)
    piece = rb.report("route_blend")["local"]
    check = rb.report("europa_reversals")["historical"]
    count = verify(y, base[:n], route[:n], new[:n], [piece["fixed"], piece["harmed"]], check["extra"][0])
    scores = po.paired(y, slice(None), base[:n], new[:n])
    equal(scores["after"], count)
    scores["by_fold"] = [po.paired(y, fold == k, base[:n], new[:n])["net"] for k in range(5)]
    equal(scores["by_fold"], np.add([r["net"] for r in rb.report("route_blend")["folds"]], check["net"][0]))
    names, inc = fr.four_choice.scored()
    equal(ids[n:], names)
    original = base[n:] >= 0.5
    decision = new[n:] >= 0.5
    hit = decision != original
    best = inc >= 0.5
    stats = dict(
        changed=int(hit.sum()),
        route=int(np.sum(original != (route[n:] >= 0.5))),
        europa=int(np.sum(decision != (route[n:] >= 0.5))),
        already=int((hit & (best == decision)).sum()),
        extra_up=int((hit & ~best & decision).sum()),
        extra_down=int((hit & best & ~decision).sum()),
        distance_before=int((original != best).sum()),
        distance_after=int((decision != best).sum()),
    )
    equal(stats["changed"], stats["route"] + stats["europa"])
    print(scores, stats, flush=True)
    return new, sources, scores, stats


def run():
    args = fr.cv.b.load_manifest()
    x, y, g, ids = args
    material = inputs(args)
    dev, names, hashes, summary = multi(args, material)
    other, sources, scores, stats = history(args, material)
    CACHE.parent.mkdir(exist_ok=True)
    if not CACHE.exists():
        tmp = CACHE.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp, ids=ids, dev=dev, panels=np.array(names), historical=other[: len(y)], full=other[len(y) :]
        )
        tmp.replace(CACHE)
    with np.load(CACHE) as z:
        equal(ids, z["ids"])
        equal(np.vstack([dev, z["historical"]]), np.vstack([z["dev"], other[: len(y)]]))
        equal(z["full"], other[len(y) :])
    out = dict(
        protocol=PROTOCOL,
        baseline=rb.rx.PROTOCOL,
        europa=er.PROTOCOL,
        sources=[*hashes, *sources],
        names=names,
        cache=str(CACHE.relative_to(rb.ev.ROOT)),
        sha256=rb.me.sha(CACHE),
        bytes=CACHE.stat().st_size,
        stats=summary,
        historical=scores,
        test=stats,
        limits="Performance was anticipated from the disjoint component results. These are development estimates. Predictions on the official roster only establish changes in decisions.",
    )
    (rb.me.REPORT / "route_europa.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
