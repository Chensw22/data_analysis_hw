"""Test independent fare predictions alongside a complete combination and two historical replays."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import receipt_ballot as rb, posterior_fares as pf
from experiments.local_d15.receipt_ballot import fb, ev, equal, me, kv

PROTOCOL = "8e0e501e"
NAMES = ("both", "no_update", "restored_only", "ranked_change", "up", "down", "without_bill")


def forecasts(args, context, f, missing):
    x, y, g, ids = args
    n = len(y)
    pay, _, arrays = pf.lin.design(x, g, ids)
    X, _, R, _, Z, V = arrays
    material = (np.c_[X, R], Z, V, pf.kernels(x, g, pay)[0])
    before, after = np.full((2, len(g)), np.nan)
    for k, (t, q, *_) in context.items():
        u = np.arange(n, len(g)) if k == -1 else np.flatnonzero(f == k)
        equal(q, u if k == -1 else u[np.isin(u, q)])
        assert not np.intersect1d(g[t], g[u]).size
        a = np.flatnonzero(np.isin(pay, t))
        b = np.flatnonzero(np.isin(pay, u))
        assert np.isnan(before[pay[b]]).all()
        labels = y[pay[a]]
        theta = pf.lin.coefficients(a, pf.tp.EMPTY, arrays, labels, pf.tp.EMPTY, "separate")
        cols, _ = pf.compare(np.concatenate(theta), material, a, labels, b)
        before[pay[b]], after[pay[b]] = cols[[0, 1 + pf.NAMES.index("original_same")]]
    valid = np.isfinite(after)
    equal(np.flatnonzero(valid), pay)
    equal(np.isfinite(before), valid)
    equal([valid[:n].sum(), valid[n:].sum(), (valid[:n] & missing).sum()], [3200, 1598, 9])
    prior = json.loads((me.REPORT / "posterior_replay.json").read_text())
    moved = (before >= 0.5) != (after >= 0.5)
    equal((moved[:n] & ~missing).sum(), prior["historical"]["posterior"]["eligible"])
    equal(moved[n:].sum(), prior["test"]["posterior"]["changed"])
    return valid, before >= 0.5, after >= 0.5


def study():
    data, context, options = fb.build()
    args, cell, live, panels, missing, guards, sources = data
    _, y, g, ids = args
    n = len(y)
    name, real, base, _, locked, first, last = live
    f, ranked, final = panels["historical"]
    valid, before, after = forecasts(args, context, f, missing)
    scores, _, gap = rb.simulate(cell, rb.roster(ids), context, y, g, ids, options[0])
    old = scores[-1]
    restored = scores[0]
    replay = json.loads((me.REPORT / "receipt_ballot.json").read_text())
    for key, v in zip(rb.ARMS, scores, strict=True):
        check = (cell[n:] != 4) & ~locked
        equal((v[n:][check] != real[check]).sum(), replay["results"][key]["held"]["roster"]["disagreements"])
    final = np.r_[final, last]
    ranked = np.r_[ranked, first]
    agree = final == after
    previous = final == before
    both = (old != final) & (restored != final)
    gate = (
        np.stack(
            [
                agree,
                previous,
                agree,
                agree & (ranked != final),
                agree & final,
                agree & ~final,
                np.ones_like(valid),
            ]
        )
        & valid
    )
    chosen = gate & both & ~np.concatenate(guards)
    chosen[2] = gate[2] & (restored != final) & ~np.concatenate(guards)
    proposed = chosen[:, n:]
    matched = proposed & (restored[n:] == real) & ~locked & (real == base)
    assert not (proposed & locked).any()
    assert not (matched & (last == real)).any()
    packet = json.loads((me.REPORT / "party_increment.json").read_text())["packet"]
    file = ev.ROOT / packet["file"]
    assert me.sha(file) == packet["sha256"]
    prior = pd.read_csv(file)
    equal(prior.PassengerId, name)
    extra = prior.Transported.to_numpy() != base
    equal(extra.sum(), 88)
    tag = cell * 2 + final
    rng = np.random.default_rng(fb.risk.SEED)
    stats = {}
    for h, key in enumerate(NAMES):
        take = chosen[h, :n] & ~missing
        cost = gate[h, :n] & missing & (final[:n] != y)
        rows = np.flatnonzero(take | cost)
        flags = np.zeros((n, 24), int)
        flags[rows, 2 * tag[rows] + (final[rows] != y[rows])] = 1
        delta = flags[:, ::2].sum(1) - flags[:, 1::2].sum(1)
        nets = np.bincount(f, weights=delta).astype(int)
        mask = matched[h]
        target = np.stack([np.bincount(tag[n:][s], minlength=12) for s in (proposed[h], mask)], axis=1)
        selected = g[n:][mask]
        metrics = fb.cp.evaluate(flags, g[:n], selected, target, tag[n:][mask], rng)
        value = dict(
            orders=len(np.unique(selected)),
            proposed=int(proposed[h].sum()),
            matched=int(mask.sum()),
            overlap_party=int((mask & extra).sum()),
            up=int((mask & last).sum()),
            down=int((mask & ~last).sum()),
            fixed=int((delta > 0).sum()),
            harmed=int((delta < 0).sum() - cost.sum()),
            charged=int(cost.sum()),
            by_fold=nets.tolist(),
            by_cell_direction=target.tolist(),
            risk=metrics,
        )
        stats[key] = value
        print(key, nets, value["matched"], [v["booking"]["interval"] for v in metrics.values()], flush=True)
    main = stats["both"]
    passed = (
        main["matched"] > 0
        and min(main["by_fold"]) >= 0
        and min(v[w]["interval"][0] for v in main["risk"].values() for w in ("booking", "block")) > 0
    )
    out = np.where(matched[0], last, base)
    equal(out[locked], real[locked])
    equal(out[base != real], base[base != real])
    equal((out != real).sum(), 75 + main["matched"])
    packet = kv.archive(name, out, passed, output=me.OUT.parent / PROTOCOL / "posterior_paid.csv")
    report = dict(
        protocol=PROTOCOL,
        sources=sources,
        old=rb.PROTOCOL,
        price=pf.PROTOCOL,
        cabin_error=gap,
        results=stats,
        packet=packet,
        advance=packet["saved"],
        limits="Historical ballot approximations and the two paid models have common inputs. The outcome ranges are conditional simulations, not independent leaderboard results.",
    )
    (me.REPORT / "posterior_paid.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        study()
