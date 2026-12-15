"""Stress the same 70 incremental changes and the 145 combined changes across booking splits."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import panel_overlap as po, personal_party as pp, party_risk as pr
from experiments.local_d15.relative_party import equal, ev, inc, me, rv

PROTOCOL = "bed1e3cc"
MORE = ("aligned", "block", "third", "repeat", "macro")
PANELS = pp.rp.PANELS + MORE


def extend(bundle, blocked):
    args, cell, live, checks, previous = bundle
    x, y, g, ids = args
    n = len(y)
    yt, gt, prob, names, folds, sha = po.load()
    equal(yt, y)
    equal(gt, g[:n])
    equal(names, ("aligned", "new", *MORE[1:], "sixfold", "twelvefold"))
    _, inv = np.unique(gt, return_inverse=True)
    hist = checks["historical"][2]
    multi = np.bincount(g)[gt] > 1
    for j, key in enumerate(names):
        f = folds[j, inv]
        if key in ("sixfold", "twelvefold"):
            old = checks["6" if key == "sixfold" else "12"]
            equal(f, old[4])
            equal(prob[j], old[1])
            continue
        ref, _, bases = po.cv.up.late_transfer.inputs(key, ids, g, n)
        equal(f, ref)
        r, p = bases["ranked"], prob[j]
        assert np.isfinite(r).all()
        scope = inc.scope(multi, cell[:n], r >= 0.5, p >= 0.5, hist[0] >= 0.5, blocked)
        if key == "new":
            for a, b in zip((r, p, hist, scope, f), checks["3"], strict=True):
                equal(a, b)
        else:
            checks[key] = (r, p, hist, scope, f)
    pool = pp.cr.groups(x, g)[0]
    cols = {}
    for k, (r, p, *_) in checks.items():
        m = pp.criteria(r, p, pool[n:] if k == "test" else pool[:n])[0]
        cols[k] = np.stack([m, np.ones(len(p), bool)])
    return cols, sha


def roster(bundle, cols, prepared):
    args, cell, live, checks, _ = bundle
    _, y, g, _ = args
    n = len(y)
    name, real, base, proxy, locked, first, last = live
    _, _, _, prop, match = checks["test"]
    ref = rv.report("personal_party")["packet"]
    path = ev.ROOT / ref["file"]
    assert me.sha(path) == ref["sha256"]
    frame = pd.read_csv(path)
    equal(frame.PassengerId, name)
    keep = cols["test"][0]
    picked = match & keep
    equal(frame.Transported, np.where(picked, last, base))
    chosen = frame.Transported.to_numpy() != real
    equal(chosen, (base != real) | picked)
    _, _, _, totals, unit, bins, extra = prepared
    all_rows = (base != real) | match
    subset = chosen[all_rows]
    equal(extra[subset], picked[chosen])
    unit, bins, extra = unit[subset], bins[subset], extra[subset]
    equal(unit, g[n:][chosen])
    code = 2 * cell[n:] + last
    equal(bins[extra], 12 + code[picked])
    target = totals.copy()
    target[12:] = np.column_stack([np.bincount(code[z], minlength=12) for z in (prop & keep, picked)])
    equal(target.sum(0), [174, 145])
    equal(np.bincount(bins, minlength=24), target[:, 1])
    equal([extra.sum(), len(np.unique(unit)), len(np.unique(unit[extra]))], [70, 128, 66])
    return target, unit, bins, extra


def joint(bundle, cols, prepared, main):
    args, cell, live, checks, _ = bundle
    _, y, g, _ = args
    n = len(y)
    target, unit, bins, extra = roster(bundle, cols, prepared)
    info = prepared[0]
    rng = np.random.default_rng(pr.SEED)
    results = {}
    for key in PANELS:
        r, p, hist, scope, fold = checks[key]
        final = p >= 0.5
        active = scope & cols[key][0]
        primary = info[7] & (cell[:n] == 4) & (r >= 0.5) & ~final
        assert not (primary & active).any()
        rows = np.flatnonzero(primary | active)
        group = np.where(primary, info[8], 12 + 2 * cell[:n] + final)
        flags = np.zeros((n, 48), int)
        flags[rows, 2 * group[rows] + (final[rows] != y[rows])] = 1
        equal(flags[:, :24], pr.indicators(info, (fold, r >= 0.5, final))[:, :24])
        data = np.vstack(
            [flags.sum(0), pr.rs.samples(flags, g[:n], rng), pr.rs.samples(flags, (g[:n] - 1) // 128, rng)]
        ).reshape(-1, 24, 2)
        count = data[0]
        equal(count[12:].sum(0), [main[key]["fixed"], main[key]["harmed"]])
        if key == "historical":
            equal(count[:12].sum(0), [123, 61])
        result = dict(
            earth_other_down=[*count[14].tolist(), *target[14].tolist()], parent=count[:12].sum(0).tolist()
        )
        for mode in ("cells", "direction"):
            draws, table, idx = data, target, bins
            if mode == "cells":
                draws = np.concatenate(
                    [data[:, :12], data[:, 12:].reshape(len(data), 6, 2, 2).sum(2)], axis=1
                )
                table = np.vstack([target[:12], target[12:].reshape(6, 2, 2).sum(1)])
                idx = np.where(extra, 12 + (bins - 12) // 2, bins)
            rates = pr.rates(draws, table)
            exact = pr.distribution(rates[0, idx][extra], unit[extra])
            assert exact == main[key][mode]["fixed"]
            lower = {}
            for name, z in zip(("booking", "block"), np.split(rates[1:], 2), strict=True):
                lower[name] = pr.simulation(z, unit, idx, extra, rng, include_original=True)
            result[mode] = lower
        results[key] = result
        print(
            key,
            result["earth_other_down"],
            result["parent"],
            [v["interval"] for v in result["direction"]["booking"].values()],
            flush=True,
        )
    return results


def run():
    source = inc.inputs()
    bundle = pp.rp.inputs(source)
    cols, sha = extend(bundle, source[4][3])
    stats = pp.rp.compare(bundle, cols, ("personal", "unfiltered"), panels=PANELS)
    main = stats["personal"]
    for current, prior, name in (
        (main, "personal_party", "personal"),
        (stats["unfiltered"], "relative_party", "all"),
    ):
        old = rv.report(prior)["stats"][name]
        for key in pp.rp.PANELS:
            assert current[key] == old[key]
    checks = joint(bundle, cols, pr.prepare(source), main)
    minima = {}
    for k in PANELS:
        pairs = [(mode, unit) for mode in ("cells", "direction") for unit in ("booking", "block")]
        minima[k] = dict(
            unsupported=max(main[k][m]["unsupported"] for m, u in pairs),
            extra=min(main[k][m][u]["interval"][0] for m, u in pairs),
            joint_extra=min(checks[k][m][u]["extra"]["interval"][0] for m, u in pairs),
            both=min(checks[k][m][u]["both"]["interval"][0] for m, u in pairs),
        )
    print(minima)
    passed = all(
        not minima[k]["unsupported"] and min(minima[k][m] for m in ("extra", "joint_extra", "both")) > 0
        for k in MORE
    )
    report = dict(
        protocol=PROTOCOL,
        source=rv.report("personal_party")["packet"]["sha256"],
        archives=sha,
        seed=pr.SEED,
        draws=pr.rs.DRAWS,
        repeats=pr.REPEATS,
        panels=list(PANELS),
        extra_panels=list(MORE),
        new_checks_pass=passed,
        promote=passed and main["passed"],
        minima=minima,
        earth_other_down_columns=["fixed", "harmed", "proposed", "retained"],
        joint=checks,
        incremental=stats,
        limits="Repeated splits share outcomes and a fixed, out-of-booking historical proxy. Outcome simulations assume transport of cell correction rates, with shared draws within each order. The three-fold stress test remains separate.",
    )
    (me.REPORT / "party_panels.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
