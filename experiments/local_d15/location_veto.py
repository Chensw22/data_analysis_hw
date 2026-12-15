"""Check whether a recovered location warrants cancelling a previously proposed downgrade."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import cross_deck_replay as cd, extended_vote as vote, keep_vote as kv
from experiments.local_d15.cross_deck_replay import mt, mask, loc, cv, lr, rb

PROTOCOL = "26084489"


def change(area, ref, p):
    return area & (ref < 0.5) & (p >= 0.5)


def hits(y, g, move):
    n = int(move.sum())
    fixed = int(y[move].sum())
    return dict(
        rows=n, orders=len(np.unique(g[: len(y)][move])), fixed=fixed, harmed=n - fixed, net=2 * fixed - n
    )


def simulation(args, geometry, fold, pair, masks, prior):
    x, y, g, _ = args
    n = len(y)
    ref = pair[0]
    update, matched = mt.transfer(geometry, y, g, fold, pair, masks[1])
    peak = matched & (geometry[2][:n] == 2) & (geometry[5][:n] >= 0.5)
    p = update[0]
    all_changes = change(peak, ref, p)
    active = all_changes & ~prior
    old = masks[0] != ""
    child = x.Age.lt(13).fillna(False).to_numpy(bool)[:n]
    awake = x.CryoSleep.eq("False").fillna(False).to_numpy(bool)[:n]
    validate = np.flatnonzero(~prior & x.Deck.notna().to_numpy()[:n])
    assert len(validate) == 6652
    records = {
        name: hits(y, g, m)
        for name, m in (
            ("all", all_changes),
            ("primary", active),
            ("child", active & child),
            ("awake_child", active & child & awake),
            ("extra", active & ~old),
        )
    }
    adjusted = np.where(active, p, ref)
    passed = records["primary"]["net"] > 0 and records["child"]["net"] >= 0
    for name, unit in (("order", g), ("block", (g - 1) // 128)):
        metrics = mt.uncertainty(
            unit[validate], y[validate], ref[None, validate], adjusted[None, None, validate]
        )[0]
        cv.equal(metrics[0, 0], records["primary"]["net"])
        records[name] = dict(net=metrics[0].tolist(), log_gain=metrics[1].tolist())
        passed &= bool(metrics[0, 1] > 0)
    records.update(passed=passed)
    return records


def witnesses(args, choice):
    # The local rule for a single visible G cabin does not require the global ordering solver.
    x, y, g, ids = args
    n = len(y)
    _, planet, _ = mask.origin.planets(x, g, ids)
    in_g = x.Deck.eq("G").fillna(False).to_numpy(bool)
    other = np.bincount(g, weights=in_g)[g] - in_g
    use = (
        planet.eq("Earth").fillna(False).to_numpy(bool)
        & (x[mt.trees.FEES].sum(axis=1).to_numpy() == 0)
        & (other > 0)
    )
    known = use & x.Deck.notna().to_numpy()
    missing = use & ~known
    match = x.loc[in_g].groupby(g[in_g])[["Side", "CabinNumber"]]
    assert (match.nunique() == 1).all().all()
    room = match.first().reindex(g[missing])
    direct = ("G/" + room.CabinNumber.astype(int).astype(str) + "/" + room.Side).to_numpy()
    with np.load(mask.CACHE) as z:
        cv.equal(ids, z["ids"])
        cv.equal(z["actual"][1, missing], direct)
    assert (in_g[known]).all()
    return dict(
        confirmed=[int(known[:n].sum()), int(known[n:].sum())],
        orders=len(np.unique(g[known])),
        missing=int(missing.sum()),
        formal_witnesses=other[n:][choice].astype(int).tolist(),
    )


def real(args, data, panels, folds, base):
    x, y, g, ids = args
    n = len(y)
    X, lookup, group, known, target, w, _ = data
    active = target & (group == 2) & (w >= 0.5)
    assert x.Deck.isna().to_numpy()[active].all()
    report = rb.report("route_europa")
    with np.load(rb.ev.ROOT / report["cache"]) as z:
        cv.equal(z["ids"], ids)
        hist, full = z["historical"], z["full"]
    coefs = []
    observed = {}
    passed = True
    for name, f, r in zip(panels, folds, base, strict=True):
        splits = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f)]
        p, _ = loc.panel(data, y, g, r, splits)
        selected = change(active[:n], r, p[loc.NAMES.index("nonpayer")])
        observed[name] = hits(y, g, selected)
        passed &= observed[name]["net"] >= 0
        coefs.extend(t for t, _ in splits)
    _, _, historical, _ = rb.load(args)
    plans = []
    for k, t, q, other in rb.me.plans(ids[:n]):
        cv.equal(np.flatnonzero(historical == k), np.sort(np.r_[q, other]))
        plans.append((t, np.r_[q, other]))
        coefs.append(t)
    p, _ = loc.panel(data, y, g, hist, plans)
    moves = change(active[:n], hist, p[loc.NAMES.index("nonpayer")])
    by_fold = [hits(y, g, moves & (historical == j)) for j in range(5)]
    historical_total = hits(y, g, moves)
    passed &= historical_total["net"] > 0 and min(m["net"] for m in by_fold) >= 0
    # The historic proxy additionally requires agreement on the original positive direction.
    idx, tags, _, lower, proxy, _, _ = vote.held(args, cv.at.profiles(x, g)[0], False)
    cv.equal(historical[idx], tags)
    proxy_set = np.zeros(n, bool)
    proxy_set[idx] = lower & proxy
    evidence = dict(
        panels=observed,
        historical=historical_total,
        by_fold=by_fold,
        proxy=hits(y, g, moves & proxy_set),
        passed=passed,
    )
    out, _ = loc.panel(data, y, g, full, [(np.arange(n), np.arange(len(full)))], n)
    adjusted = out[loc.NAMES.index("nonpayer")]
    choice = change(active[n:], full, adjusted)
    # On the test roster keep its original probabilities fixed and vary only the location fit.
    q = np.flatnonzero(choice)
    trial = []
    for t in [*coefs, np.arange(n)]:
        tr = t[known[t]]
        assert not np.intersect1d(g[tr], g[n:]).size
        beta = loc.po.estimate(X[tr], y[tr])
        slope = (lookup @ beta[-3:])[2]
        src = known & (group == 2)
        pool = np.where(g[q + n, None] != g[src], w[src], np.nan)
        intercept = loc.integrate(pool, np.full(len(q), slope), full[q])
        trial.append(expit(intercept + w[n + q] * slope))
    cv.equal(len(coefs), 47)
    np.testing.assert_allclose(trial[-1], adjusted[q], rtol=0, atol=1e-12)
    spread = np.stack(trial[:-1])
    stability = dict(
        fits=len(coefs),
        support=(spread >= 0.5).sum(0).tolist(),
        low=spread.min(0).tolist(),
        high=spread.max(0).tolist(),
        before=full[q].tolist(),
        after=adjusted[q].tolist(),
    )
    return evidence, choice, stability


def retain(ids, choice, qualified):
    names, s = rb.fr.four_choice.scored()
    cv.equal(names, ids)
    best = s >= 0.5
    counts = {}
    for key, size in (("extended_full", 75), ("personal_party", 145)):
        packet = rb.report(key)["packet"]
        source = rb.ev.ROOT / packet["file"]
        assert rb.me.sha(source) == packet["sha256"]
        frame = pd.read_csv(source)
        cv.equal(frame.PassengerId, names)
        old = frame.Transported.to_numpy(bool)
        cv.equal((old != best).sum(), size)
        restore = choice & best & ~old
        revised = old | restore
        cv.equal(revised != best, (old != best) & ~restore)
        counts[key] = dict(
            source=packet["sha256"], cancelled=int(restore.sum()), remaining=int((revised != best).sum())
        )
        if size == 75:
            pred = revised
            qualified &= bool(restore.any())
    output = mask.OUT.parent / PROTOCOL / "location_veto.csv"
    packet = kv.archive(names, pred, qualified, output=output)
    return counts, packet


def run():
    args, panels, folds, base, _, _, sources = lr.references()
    x, y, g, ids = args
    data, _, info = cd.extended(args)
    actual, choice, stable = real(args, data, panels, folds, base)
    audit = witnesses(args, choice)
    print(actual, stable, audit, flush=True)
    subset, masks, prior, _, _ = mt.read(*args)
    geometry = loc.design(x, g, ids, len(y))
    results = {}
    tree = mt.tree_data(x, g, ids)
    for model, panel, view in (("tree", 0, tree), ("blocked", 1, tree), ("global", 0, None)):
        files = {}
        pair = mt.blind_pairs(view, y, g, ids, subset[panel], files)
        if view is None:
            assert files == rb.report("masked_global")["files"]
        r = simulation(args, geometry, subset[panel], pair, masks[panel], prior)
        results[model] = r
        print(model, r, flush=True)
    keep = (
        actual["passed"]
        and all(r["passed"] for r in results.values())
        and min(stable["support"], default=0) == 47
    )
    counts, packet = retain(ids[len(y) :], choice, keep)
    report = dict(
        protocol=PROTOCOL,
        sources=sources,
        masks=info["sha256"],
        actual=actual,
        simulated=results,
        position_only=stable,
        witnesses=audit,
        files=counts,
        packet=packet,
        limits="One formal change was inspected before validation. Simulated gaps use base classifiers. Some historical cases may not satisfy the previous vote rule. No upload.",
    )
    print(counts, packet, flush=True)
    (cv.REPORT / "location_veto.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
