"""Does a high-price endpoint veto improve the other predictors on held bookings?"""

import hashlib
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import joint_direction as jd, paid_endpoints as pe

ps, cv, rb, jc = pe.ps, pe.cv, jd.rb, jd.jc
PROTOCOL = "dfdd4bf9"
CACHE = jd.rc.OUT.parent / PROTOCOL / "endpoints.npz"
MODELS = ("route", "integrated")
ARMS = ("upper", "lower", "both", "half", "remove")


def bound(base, rows, values):
    low, high, _, mix = values
    assert np.isfinite(values).all() and np.all(low <= mix + 1e-12) and np.all(mix <= high + 1e-12)
    p = base[rows]
    rest = (p - 0.25 * mix) / 0.75
    assert np.all((rest >= -1e-12) & (rest <= 1 + 1e-12))
    out = np.tile(base, (len(ARMS), 1))
    out[:, rows] = np.stack(
        [np.minimum(p, high), np.maximum(p, low), np.clip(p, low, high), (rest + mix) / 2, rest]
    )
    np.testing.assert_array_equal(
        out[0] >= 0.5, (base >= 0.5) & (np.bincount(rows, weights=high < 0.5, minlength=len(base)) == 0)
    )
    # Saturated response tails only affect numerical log scores.
    return out.clip(1e-12, 1 - 1e-12)


def collect(args, names, folds, base, previous, fresh):
    x, y, g, ids = args
    n = len(y)
    pay, _, original = ps.lin.design(x, g, ids)
    opts, deck = jc.cr.study(x, g, pay, original)
    assert deck == rb.report("conditional_rank")["deck"]
    rooms, extra, _ = jc.cd.extended(args)
    joint = rb.report("joint_corrections")
    data, bank, rows, service = ps.pc.inputs(x, g)
    cv.equal(pay, bank)
    hist, adjusted, plans, _ = jc.predictions(args, rooms, extra, opts, pay)
    ref = np.stack([hist, adjusted[0]])
    assert jc.official(ids[n:], hist[n:], adjusted[:, n:]) == joint["formal"]
    plans.append((np.arange(n), np.arange(n, len(g))))
    partial = ps.pc.partial_design(x, g, data, pay, rows, service)
    ready = np.sort(np.r_[pay, rows])
    cv.equal([sum(ready < n), sum(ready >= n)], [3568, 1788])
    actual = np.stack([pe.replay(y, g, plans, a, pay, rows, partial, len(g))[:, ready] for a in opts[1:3]])
    _, _, fold, _ = rb.load(args)
    check = rb.estimates(args, fold, opts[1:3])[0][:, ready]
    np.testing.assert_allclose(actual[:, 3], check, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        ref[1, ready], ref[0, ready] + 0.25 * (check[1] - check[0]), atol=1e-12, rtol=0
    )
    print("verified original five training sets", flush=True)
    rows = rows[rows < n]
    partial = ps.pc.partial_design(x, g, data, pay, rows, service)
    paid = ready[ready < n]
    design = pay, None, None, None, rows, partial, paid
    dev = []
    combined = []
    for key, f, before, r in zip(names, folds, previous, base, strict=True):
        old, route, integrated = [pe.panel(y, g, f, design, o) for o in opts[:3]]
        np.testing.assert_allclose(before[paid] + 0.25 * (route[3] - old[3]), r[paid], atol=1e-12, rtol=0)
        if key == "fresh":
            cv.equal(route[3], fresh[paid])
        split = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f)]
        free = jc.cd.replay(rooms, extra, y, g, r, split)[0][0]
        cv.equal(free[paid], r[paid])
        free[paid] += 0.25 * (integrated[3] - route[3])
        assert ps.po.paired(y, slice(None), r, free) == joint["primary"][key]
        combined.append(free)
        dev.append([route, integrated])
    panel = np.stack([base, np.stack(combined)])
    endpoints = np.stack(dev, axis=1)
    return paid, panel, endpoints, ready, ref, actual, fold


def summarize(args, names, folds, rows, panels, values):
    _, y, g, _ = args
    trials = {}
    for model, p, r in zip(MODELS, panels, values, strict=True):
        parts = [(base, bound(base, rows, e)) for base, e in zip(p, r, strict=True)]
        stats = ps.evaluate(args, folds, names, parts, ARMS)
        stats["repeated"] = jc.repeated(y, g, parts)
        stats["coverage"] = jc.pr.vt.coverage(args, folds[-2], panels[0], parts)
        if model == "route":
            cv.equal([v["net"] for v in stats["primary"].values()], [4, 1, 2, 4, 2, 3, 2, 1, 4])
        else:
            full = [(base, new[:1]) for base, (_, new) in zip(panels[0], parts, strict=True)]
            stats["versus_route"] = ps.evaluate(args, folds, names, full, ("integrated_upper",))
            stats["versus_route"]["repeated"] = jc.repeated(y, g, full)
        trials[model] = stats
        print(model, stats["primary"], stats["repeated"], flush=True)
    return trials


def history(args, fold, rows, refs, values):
    _, y, g, ids = args
    n = len(y)
    result = {}
    changed = []
    for model, base, v in zip(MODELS, refs, values, strict=True):
        out = bound(base, rows, v)
        down = (base >= 0.5) & (out[0] < 0.5)
        changed.append(down)
        stats = {}
        for name, p in zip(ARMS, out, strict=True):
            stats[name] = ps.po.paired(y, slice(None), base[:n], p[:n])
            stats[name]["by_fold"] = [ps.po.paired(y, fold == k, base[:n], p[:n])["net"] for k in range(5)]
        stats["test_crosses"] = int(down[n:].sum())
        stats["high_digest"] = hashlib.sha256(v[1].round(8).astype("<f8").tobytes()).hexdigest()
        stats["full_digest"] = hashlib.sha256(out[0].round(8).astype("<f8").tobytes()).hexdigest()
        if model == "integrated":
            stats["versus_route"] = ps.po.paired(y, slice(None), refs[0, :n], out[0, :n])
        result[model] = stats
        print(model, stats["upper"], stats["test_crosses"], stats["high_digest"], flush=True)
    return result, np.stack(changed)


def proxies(args):
    source = jd.rp.inc.inputs()
    _, _, live, _, _, _ = source
    for i in (1, 2, 3):
        cv.equal(source[0][i], args[i])
    plain, restored, blocked, reserved, pieces = jd.rc.complete(source, jd.rp.inputs(source), jd.ballot)
    assert pieces == rb.report("receipt_complete")["expanded"]
    name, best, _, _, locked, _, _ = live
    ids, p = rb.fr.four_choice.scored()
    cv.equal(name, ids)
    cv.equal(best, p >= 0.5)
    cv.equal(locked.sum(), 34)
    assert not (locked & ~reserved).any()
    return np.stack([plain, restored]), blocked, reserved, best, locked


def transfer(args, fold, moves, views, blocked, reserved, best, locked):
    _, y, g, ids = args
    n = len(y)
    packet = rb.report("location_veto")["packet"]
    path = rb.ev.ROOT / packet["file"]
    assert rb.me.sha(path) == packet["sha256"]
    df = pd.read_csv(path)
    cv.equal(df.PassengerId, ids[n:])
    backup = df.Transported.to_numpy(bool)
    cv.equal((backup != best).sum(), 74)
    reports = {}
    for key, m in zip(MODELS, moves, strict=True):
        use = m[:n] & ~blocked
        stats = {}
        gains = []
        eligible = True
        for tag, proxy in zip(("plain", "restored"), views, strict=True):
            gain, rec = jd.paired(fold, y, proxy[:n], np.zeros(n, bool), use)
            gains.append(gain)
            eligible &= min(rec["by_fold"]) >= 0
            stats[tag] = rec
        worst = np.minimum(*gains)
        stats["order"] = jd.interval(g[:n], worst)
        stats["block"] = jd.interval((g[:n] - 1) // 128, worst)
        eligible &= min(stats["order"][1], stats["block"][1]) > 0
        changed = m[n:] & best & ~locked
        new = best & ~changed
        cv.equal(new[locked], best[locked])
        stats["test"] = dict(
            raw=int(m[n:].sum()),
            protected=int((m[n:] & locked).sum()),
            down=int(changed.sum()),
            extra_simulation_guard=int((changed & reserved).sum()),
            overlap_74=int((changed & (best != backup)).sum()),
            difference_from_74=int((backup != new).sum()),
            proxy_disagreements=((views[:, n:] != best) & m[n:]).sum(1).tolist(),
        )
        stats["blocked"] = int((m[:n] & blocked).sum())
        stats["packet"] = jd.kv.archive(
            ids[n:], new, bool(eligible and changed.any()), output=CACHE.parent / (key + "_down.csv")
        )
        reports[key] = stats
        print(key, stats, flush=True)
    return reports


def run():
    args, names, folds, base, previous, fresh, sources = ps.references()
    _, y, g, ids = args
    paid, panels, dev, rows, refs, values, fold = collect(args, names, folds, base, previous, fresh)
    stats = summarize(args, names, folds, paid, panels, dev)
    past, moves = history(args, fold, rows, refs, values)
    proxy = proxies(args)
    checks = transfer(args, fold, moves, *proxy)
    for key in MODELS:
        h = past[key]["upper"]
        stats[key]["history_pass"] = h["net"] > 0 and h["log_gain"] > 0 and min(h["by_fold"]) >= 0
    passed = all(stats[k]["advance"] and stats[k]["history_pass"] for k in MODELS)
    CACHE.parent.mkdir(exist_ok=True, parents=True)
    arrays = dict(
        ids=ids,
        folds=folds,
        panels=panels,
        paid=paid,
        dev=dev,
        rows=rows,
        base=refs,
        full=values,
        fold=fold,
        views=proxy[0],
        blocked=proxy[1],
        reserved=proxy[2],
        best=proxy[3],
        locked=proxy[4],
    )
    np.savez_compressed(CACHE, **arrays)
    with np.load(CACHE) as saved:
        for k, a in arrays.items():
            cv.equal(saved[k], a)
    report = dict(
        protocol=PROTOCOL,
        models=MODELS,
        methods=ARMS,
        names=names,
        sources=sources,
        cache=str(CACHE.relative_to(rb.ev.ROOT)),
        sha256=rb.me.sha(CACHE),
        stats=stats,
        historical=past,
        transfer=checks,
        advance=passed,
        limits="Upper endpoint selected on nine development partitions. Historical simulation uses the same passengers. Endpoint is conditional on a hypothetical state, not a bound on actual risk.",
    )
    (cv.REPORT / "upper_bound.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
