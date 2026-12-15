"""Assess changes to bookings of at least two passengers outside the fixed down-only candidate."""

import json
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.local_d15 import matched_both as mb, stage_calibration as sc
from experiments.local_d15.matched_both import od, om, rs, ev, me, kv, equal

PROTOCOL = "60b889f0"
OUT = me.OUT.parent / PROTOCOL


def inputs():
    args, cell, _ = ev.stage.roster()
    x, y, g, ids = args
    n = len(y)
    assert "Transported" not in x
    equal(np.bincount(g)[g], x.BookingSize.to_numpy())
    assert not np.intersect1d(g[:n], g[n:]).size
    ctx = od.bank(x, g, ids)
    live, _ = od.test(args, cell, ctx)
    info, _ = od.history(args, cell, ctx)
    prev, first, last, fold, known, missing = info
    path = om.OUT / "combined.npz"
    record = json.loads((me.REPORT / "other_missing.json").read_text())
    assert me.sha(path) == record["sha256"]
    with np.load(path) as z:
        equal(z["ids"], ids[:n])
        historical = z["fold"]
        ranked = z["ranked"] >= 0.5
        final = z["combined"] >= 0.5
    equal(fold[known], historical[known])
    equal(first[known], ranked[known])
    equal(last[known], final[known])
    earlier = mb.reference(args)
    for early, proxy in ((False, prev), (True, earlier)):
        idx, k, _, down, v, _, c = ev.held(args, cell, early)
        equal(k, historical[idx])
        equal(c, final[idx])
        equal(down, ranked[idx] & ~final[idx])
        proxy[idx] = v
    equal(known | (cell[:n] == 4), ~missing)
    equal([missing.sum(), (final[~missing] == y[~missing]).sum(), (final == y).sum()], [21, 7455, 7468])
    name, real, base, proxy, protected, a, b = live
    early_live = ev.test_reference(args, cell, True)
    equal(early_live[0], name)
    equal(early_live[1], real)
    blocked, reserve = mb.protected(args, cell, live)
    equal([blocked.sum(), reserve.sum(), protected.sum()], [28, 10, 34])
    assert not (reserve & ~protected).any()
    f, probs, _, sources = sc.inputs(y, g, ids)
    panels = {"historical": (historical, ranked, final)}
    for i, (count, folder) in enumerate(
        zip(
            (3, 6, 12), (sc.cv.b.output_dir(False, False, seed=sc.cv.SEED), sc.cv.OUT, sc.tw.OUT), strict=True
        )
    ):
        with np.load(folder / "replay.npz") as z:
            equal(z["ids"], ids[:n])
            equal(z["fold"], f % count)
            panels[str(count)] = (z["fold"], z["ranked"] >= 0.5, probs[i] >= 0.5)
    _, firsts, inv = np.unique(g[:n], return_index=True, return_inverse=True)
    for folds, _, _ in panels.values():
        equal(folds[firsts][inv], folds)
    # The existing 75 changes use this same proxy and exclude the protected roster.
    parent = (cell[n:] == 4) & a & ~b & proxy & real & ~protected
    equal(parent, base != real)
    equal(parent.sum(), 75)
    return (
        args,
        cell,
        live,
        panels,
        (prev, earlier, missing, blocked, reserve, early_live[2]),
        [record["sha256"], *sources],
    )


def scope(party, cell, ranked, final, proxy, hold):
    original = (cell == 4) & ranked & ~final & proxy
    return party & ~hold & ~original & (proxy != final)


def roster(args, cell, live, reserve, proxy):
    _, y, g, _ = args
    n = len(y)
    name, real, base, _, locked, first, last = live
    party = np.bincount(g)[g[n:]] > 1
    proposed = scope(party, cell[n:], first, last, proxy, reserve)
    match = proposed & (real == proxy) & ~locked & (real == base)
    assert not (match & (real == last)).any()
    group = cell[n:] * 2 + last.astype(int)
    targets = np.array([np.bincount(group[i], minlength=12) for i in (proposed, match)]).T
    summary = dict(
        eligible=int(proposed.sum()),
        matched=int(match.sum()),
        orders=len(np.unique(g[n:][match])),
        protected_outside_gate=int((proposed & locked).sum()),
        up=int((match & last).sum()),
        down=int((match & ~last).sum()),
    )
    return proposed, match, targets, summary


def evaluate(y, g, cell, panels, proxy, missing, blocked, targets):
    n = len(y)
    history = panels["historical"][0]
    party = np.bincount(g)[g[:n]] > 1
    outs = {}
    for label, (fold, ranked, final) in panels.items():
        chosen = scope(party, cell[:n], ranked, final, proxy, blocked) & ~missing
        # Give no credit to unavailable votes and charge even noneligible errors.
        cost = missing & (final != y)
        rows = np.flatnonzero(chosen | cost)
        ok = final == y
        bins = cell[:n] * 2 + final.astype(int)
        flags = np.zeros((n, 24), int)
        flags[rows, 2 * bins[rows] + (~ok[rows]).astype(int)] = 1
        by_fold = np.zeros((5, 24), int)
        np.add.at(by_fold, history[rows], flags[rows])
        total = flags.sum(0)
        equal(total, by_fold.sum(0))
        rng = np.random.default_rng(rs.SEED)
        sets = (g[:n], (g[:n] - 1) // 128)
        draws = np.vstack([total, total - by_fold, *[rs.samples(flags, ids, rng) for ids in sets]]).reshape(
            -1, 12, 2
        )
        comparisons = {
            k: rs.evaluate(draws, index, targets)
            for k, index in (
                ("all", np.zeros(12, int)),
                ("cells", np.arange(12) // 2),
                ("direction", np.arange(12)),
            )
        }
        delta = (chosen & ok).astype(int) - (chosen & ~ok) - cost
        by = np.bincount(fold, weights=delta).astype(int)
        fixed = int((chosen & ok).sum())
        harmed = int((chosen & ~ok).sum())
        equal(delta.sum(), fixed - harmed - cost.sum())
        equal(by.sum(), delta.sum())
        outs[label] = dict(
            fixed=fixed,
            harmed=harmed,
            uncovered_charge=int(cost.sum()),
            net_by_split=by.tolist(),
            orders=len(np.unique(g[:n][chosen])),
            **comparisons,
        )
        print(
            label,
            fixed,
            harmed,
            int(cost.sum()),
            by,
            [(k, v["point"], v["booking"]) for k, v in comparisons.items()],
            flush=True,
        )
    return outs


def run():
    args, cell, live, panels, flags, sources = inputs()
    _, y, g, ids = args
    n = len(y)
    name, real, base, proxy, locked, _, last = live
    previous, earlier, missing, blocked, reserve, old = flags
    proposed, match, targets, summary = roster(args, cell, live, reserve, proxy)
    print(summary, flush=True)
    equal([proposed.sum(), match.sum()], [112, 88])
    stats = evaluate(y, g, cell, panels, previous, missing, blocked, targets)
    _, alt, t0, early_summary = roster(args, cell, live, reserve, old)
    early = evaluate(y, g, cell, {"historical": panels["historical"]}, earlier, missing, blocked, t0)
    historical = stats["historical"]
    equal([historical[k] for k in ("fixed", "harmed", "uncovered_charge")], [144, 54, 8])
    passed = min(historical["net_by_split"]) >= 0
    for key in ("all", "cells"):
        estimate = historical[key]
        passed &= min(estimate["booking"][0], estimate["block"][0], *estimate["leave_one_fold_out"]) > 0
        passed &= min(stats[k][key]["point"] for k in ("6", "12")) > 0
    candidate = np.where(match, last, base)
    equal(name, ids[n:])
    equal(candidate[locked], real[locked])
    equal(candidate[base != real], base[base != real])
    equal(candidate != base, match)
    equal(candidate != real, (base != real) | match)
    equal((candidate != real).sum(), 163)
    packet = kv.archive(name, candidate, passed, output=OUT / "party_increment.csv")
    report = dict(
        protocol=PROTOCOL,
        sources=sources,
        seed=rs.SEED,
        draws=rs.DRAWS,
        test=summary,
        protected=dict(held=int(blocked.sum()), visible=int(reserve.sum()), official=int(locked.sum())),
        total_changes=int((candidate != real).sum()),
        total_orders=len(np.unique(g[n:][candidate != real])),
        stats=stats,
        early=dict(test=early_summary, common=int((alt & match).sum()), stats=early),
        columns=[
            "development_repaired",
            "development_harmed_including_uncovered",
            "test_proxy",
            "test_matched",
        ],
        leave_one_out="Remove each historical fold, holding the target mix fixed. Direction bins use cell then down/up.",
        packet=packet,
        advance=packet["saved"],
        limits="Exploratory. Held historical votes are proxies. The transfer of rates to the roster is conditional; intervals do not include variation in future outcomes, selection or incomplete protection coverage.",
    )
    (me.REPORT / "party_increment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(packet, flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
