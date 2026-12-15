"""Test whether low-state upward changes survive region selection and a different starting classifier."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import upper_bound as ub

ps, cv, jd, rb = ub.ps, ub.cv, ub.jd, ub.rb
PROTOCOL = "95ea07d6"
METHODS = ("non_f", "cross_only")
NAMES = ("agreement", "both_positive", "integrated")
SEED = 20270322


def updated(prob, values, rows, cell):
    # Upper bounds precede the regional floor in both arms.
    base = prob.copy()
    floor = prob.copy()
    base[..., rows] = np.minimum(prob[..., rows], values[..., 1, :])
    floor[..., rows] = np.maximum(base[..., rows], values[..., 0, :])
    low = base.clip(1e-12, 1 - 1e-12)
    high = floor.clip(1e-12, 1 - 1e-12)
    allowed = cell == 1
    rise = (low < 0.5) & (high >= 0.5)
    primary = np.where(allowed, high, low)
    flags = values[..., 0, :] >= 0.5
    cv.equal(rise[..., rows], (prob[..., rows] < 0.5) & flags)
    return low, high, primary, np.where(rise, primary, low)


def selection(y, g, cell, folds, base, proposed):
    # The three-fold model excludes both the query and calibration orders.
    # A six-fold model can be used only if its training data still excludes both.
    f = folds[-2]
    cv.equal(f % 3, folds[1])
    cv.equal(f % 6, folds[-3])
    record = {}
    pairs = []
    for j, count in ((-3, 6), (-2, 12)):
        table = []
        chosen = base[j].copy()
        for k in range(count):
            q = folds[j] == k
            gain = np.zeros(3, int)
            count_change = np.zeros(3, int)
            for stage in (1, -3):
                match = f % 6 == k % 6
                use = (~q) & (f % 3 == k % 3) & (match if stage == -3 else ~match)
                if not use.any():
                    continue
                dep = folds[stage]
                cv.equal(len(np.unique(dep[use | q])), 1)
                tr = dep != dep[q][0]
                assert not np.intersect1d(g[tr], g[q | use]).size
                assert not np.intersect1d(g[use], g[q]).size
                active = use & (base[stage] < 0.5) & (proposed[stage] >= 0.5)
                gain += np.bincount(cell[active], weights=2 * y[active].astype(int) - 1, minlength=3).astype(
                    int
                )
                count_change += np.bincount(cell[active], minlength=3)
            take = q & np.isin(cell, np.flatnonzero(gain > 0))
            chosen[take] = proposed[j, take]
            table.append(
                dict(
                    rows=count_change.tolist(), net=gain.tolist(), selected=np.flatnonzero(gain > 0).tolist()
                )
            )
        pairs.append((base[j], chosen[None]))
        record[str(count)] = dict(training=table, score=ps.po.paired(y, slice(None), base[j], chosen))
    for name, unit in (("orders", g), ("blocks", (g - 1) // 128)):
        record[name] = cv.up.sleep_propensity.assess(y, unit, pairs, ("selected",))[0]["selected"]
    return record


def multiplicity(y, unit, cell, orig, upper, both):
    _, label = np.unique(unit, return_inverse=True)

    def correct(a):
        return ((a >= 0.5) == y).astype(int)

    columns = {}
    for k, model in enumerate(ub.MODELS):
        for name, change in (
            ("upper", correct(upper[k]) - correct(orig[k])),
            ("lower", correct(both[k]) - correct(upper[k])),
        ):
            for c in range(3):
                columns[f"{model}_{name}_{c}"] = np.bincount(label, weights=change.mean(0) * (cell == c))
    z = np.column_stack(list(columns.values()))
    z = z[(z != 0).any(1)]
    scale = np.linalg.norm(z, axis=0)
    z /= np.where(scale > 0, scale, 1.0)
    observed = z.sum(0)
    rng = np.random.default_rng(SEED)
    null = np.vstack([(2 * rng.integers(0, 2, (500, len(z)), dtype=np.int8) - 1) @ z for _ in range(40)])
    peak = null.max(axis=1)
    return {
        key: dict(
            stat=round(v, 4),
            individual=(int((null[:, j] >= v - 1e-10).sum()) + 1) / (len(null) + 1),
            corrected=(int((peak >= v - 1e-10).sum()) + 1) / (len(null) + 1),
        )
        for j, (key, v) in enumerate(zip(columns, observed, strict=True))
    }


def transfer(args, z, base, primary):
    _, y, g, ids = args
    n = len(y)
    cross = (base < 0.5) & (primary >= 0.5)
    both = np.all(primary >= 0.5, axis=0)
    # Restrict the positive-endpoint control to the very same eligible rows.
    cell = cv.at.profiles(args[0], g)[0]
    agree = np.zeros(len(g), bool)
    rows = z["rows"]
    agree[rows] = (cell[rows] == 1) & np.all(z["full"][:, 0] >= 0.5, axis=0)
    assert both[agree].all()
    views, best, locked = z["views"], z["best"], z["locked"]
    packet = rb.report("location_veto")["packet"]
    path = rb.ev.ROOT / packet["file"]
    assert rb.me.sha(path) == packet["sha256"]
    df = pd.read_csv(path)
    cv.equal(df.PassengerId, ids[n:])
    backup = df.Transported.to_numpy(bool)
    out = {}
    for key, request in zip(NAMES, (cross.all(0), agree, cross[1]), strict=True):
        options = request[:n] & ~z["blocked"]
        stats = {}
        gains = []
        gate = True
        for name, source in zip(("plain", "restored"), views, strict=True):
            gain, s = jd.paired(z["fold"], y, source[:n], np.ones(n, bool), options)
            gains.append(gain)
            stats[name] = s
            gate &= min(s["by_fold"]) >= 0
        for k, unit in (("orders", g[:n]), ("blocks", (g[:n] - 1) // 128)):
            stats[k] = jd.interval(unit, np.minimum(*gains))
            gate &= stats[k][1] > 0
        test = request[n:]
        pred = best | (test & ~locked)
        cv.equal(pred[locked], best[locked])
        delta = pred != best
        stats["formal"] = dict(
            considered=int(test.sum()),
            up=int(delta.sum()),
            protected=int((test & locked).sum()),
            extra_guard=int((delta & z["reserved"]).sum()),
            overlap=int((delta & (best != backup)).sum()),
            versus_backup=int((pred != backup).sum()),
            mismatch=((views[:, n:] != best) & delta).sum(1).tolist(),
        )
        if key == NAMES[0]:
            stats["packet"] = jd.kv.archive(
                ids[n:], pred, bool(gate and delta.any()), output=ub.CACHE.parents[1] / PROTOCOL / "up.csv"
            )
        out[key] = stats
        print(key, stats, flush=True)
    return out


def run():
    args, names, folds, reference, _, _, sources = ps.references()
    x, y, g, ids = args
    n = len(y)
    src = rb.report("upper_bound")
    assert src["sources"] == sources and src["sha256"] == rb.me.sha(ub.CACHE)
    with np.load(ub.CACHE) as data:
        z = dict(data)
    cv.equal(ids, z["ids"])
    cv.equal(z["folds"], folds)
    cv.equal(reference, z["panels"][0])
    cell = cv.at.profiles(x, g)[0]
    paid = z["paid"]
    assert np.isin(cell[paid], [0, 1, 2]).all()
    low, high, primary, cross = updated(z["panels"], z["dev"], paid, cell[:n])
    historical, _, past, _ = updated(z["base"], z["full"], z["rows"], cell)
    result = {}
    passed = True
    for k, key in enumerate(ub.MODELS):
        parts = [(b, np.stack([p, c])) for b, p, c in zip(low[k], primary[k], cross[k], strict=True)]
        summary = ps.evaluate(args, folds, names, parts, METHODS)
        summary["repeat"] = ub.jc.repeated(y, g, parts)
        summary["coverage"] = ub.jc.pr.vt.coverage(args, folds[-2], reference, parts)
        summary["selection"] = selection(y, g[:n], cell[:n], folds, low[k], high[k])
        h = ps.po.paired(y, slice(None), historical[k, :n], past[k, :n])
        h["by_fold"] = [
            ps.po.paired(y, z["fold"] == j, historical[k, :n], past[k, :n])["net"] for j in range(5)
        ]
        summary["history"] = h
        cv.equal(h["before"], src["historical"][key]["upper"]["after"])
        for name in names:
            cv.equal(summary["primary"][name]["before"], src["stats"][key]["primary"][name]["after"])
        all_scores = [summary["selection"][str(m)]["score"] for m in (6, 12)] + [h]
        passed &= summary["advance"] and all(min(d["net"], d["log_gain"]) > 0 for d in all_scores)
        print(key, summary["order"]["non_f"], summary["primary"]["aligned"], h, all_scores[:2], flush=True)
        result[key] = summary
    comparisons = {}
    for name, unit in (("orders", g[:n]), ("blocks", (g[:n] - 1) // 128)):
        comparisons[name] = multiplicity(y, unit, cell[:n], z["panels"], low, high)
    stats = transfer(args, z, historical, past)
    report = dict(
        protocol=PROTOCOL,
        panels=names,
        source=src["sha256"],
        metrics=result,
        tests=comparisons,
        transfer=stats,
        advance=passed,
        limits="Prior inspection of all three regions and the historical folds. Sign flips condition on fitted predictions and only cover the twelve contrasts here.",
    )
    (cv.REPORT / "regional_floor.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
