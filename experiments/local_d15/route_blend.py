"""Replay the actual quarter-bill adjustment on five original training sets and the test manifest."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import other_missing as om, route_replay as rx
from experiments.local_d15.other_missing import me, fr, equal, ev

PROTOCOL = "62acf2f9"


def report(name):
    return json.loads((me.REPORT / (name + ".json")).read_text())


def load(args):
    _, y, g, ids = args
    n = len(y)
    paths = [om.OUT / "combined.npz", fr.CACHE]
    hashes = [me.sha(p) for p in paths]
    equal(hashes, [report(m)["sha256"] for m in ("other_missing", "full_roster")])
    with np.load(paths[0]) as p, np.load(paths[1]) as z:
        equal(p["ids"], ids[:n])
        equal(z["ids"], ids[n:])
        combo = np.r_[p["combined"], z["combined"]]
        equal(((combo[:n] >= 0.5) == y).sum(), 7468)
        return hashes, combo, p["fold"], z["bill_estimate"]


def estimates(args, fold, options=None):
    x, y, g, ids = args
    n = len(y)
    data, pay, rows, service = fr.pc.inputs(x, g)
    bank, _, arrays = fr.lin.design(x, g, ids)
    equal(pay, bank)
    partial = fr.pc.partial_design(x, g, data, pay, rows, service)
    if options is None:
        options, _ = rx.rw.variants(x, g, pay, arrays)
    blank = np.array([], int)
    out = np.full((2, len(g)), np.nan)
    known = np.zeros(n, bool)

    def fill(t, q):
        assert not np.intersect1d(g[t], g[q]).size and np.isnan(out[:, q]).all()
        a, b = [np.flatnonzero(np.isin(pay, j)) for j in (t, q)]
        ask = np.isin(rows, q)
        for j, d in enumerate(options[:2]):
            params = fr.lin.coefficients(a, blank, d, y[pay[a]], blank, "separate")
            main, extra = fr.pc.predict(params, d, b, partial, ask, np.full(len(rows), np.nan))
            out[j, pay[b]] = main
            out[j, rows[ask]] = extra[0]

    for k, t, q, extra in me.plans(ids[:n]):
        equal(np.flatnonzero(fold == k), np.sort(np.r_[q, extra]))
        for a, b in zip((t, q), rx.tr.bt.same_vote.get_rows(f"fold{k}"), strict=True):
            equal(a, b)
        known[q] = True
        fill(t, np.r_[q, extra])
    fill(np.arange(n), np.arange(n, len(g)))
    active = np.isin(np.arange(len(g)), np.r_[pay, rows])
    for z in out:
        equal(np.isfinite(z), active)
    equal([active[:n].sum(), active[n:].sum(), known.sum()], [3568, 1788, 8532])
    return out, known, active, pay


def history(args, known, active, pay, standalone, move, decision):
    x, y, g, ids = args
    n = len(y)
    predict, _, valid, _ = fr.four_choice.m.u.setup(*args)
    equal(pay, np.flatnonzero(valid))
    anchors, _, _ = fr.four_choice.m.history_parts(*args, predict, valid, rx.tr.bt.starts)
    i = np.flatnonzero(known & active[:n])
    ref = np.full((2, n), np.nan)
    for k, (_, values, _) in enumerate(anchors):
        _, q = rx.tr.bt.same_vote.get_rows(f"fold{k}")
        ref[:, q] = values
    equal(np.isfinite(ref).all(0), known)
    equal([len(i), valid[i].sum()], [3558, 3191])
    native = standalone[i] & valid[i]
    equal(native.sum(), report("route_replay")["historical"]["separate"]["eligible"])
    changed = move[i] & ((ref[:, i] >= 0.5) != decision[i])
    delta = np.where(decision[i] == y[i], 1, -1) * changed
    low, high = delta.min(0), delta.max(0)
    absent = active[:n] & ~known
    return dict(
        known=len(i),
        missing=int(absent.sum()),
        missing_changes=int(move[:n][absent].sum()),
        crosses=int(move[i].sum()),
        changes=changed.sum(1).tolist(),
        net=delta.sum(1).tolist(),
        bounds=[int(low.sum()), int(high.sum())],
        order_ci=rx.tr.bootstrap(g[i], low[None])[0].tolist(),
    )


def test(ids, standalone, move, decision, full):
    names, score = fr.four_choice.scored()
    equal(ids, names)
    best = score >= 0.5
    locked = best != (ev.kv.late_transfer.official(ids) >= 0.5)
    equal(locked.sum(), 34)
    equal((standalone & full).sum(), report("route_replay")["test"]["separate"]["changed"])
    flips = move & (decision != best)
    remaining = flips & ~locked
    overlaps = {}
    for key, size in (("extended_full", 75), ("party_increment", 163)):
        packet = report(key)["packet"]
        path = ev.ROOT / packet["file"]
        assert me.sha(path) == packet["sha256"]
        csv = pd.read_csv(path)
        equal(csv.PassengerId, ids)
        mask = csv.Transported.to_numpy() != best
        equal(mask.sum(), size)
        assert not np.any(locked & mask)
        overlaps[key] = int((remaining & mask).sum())
    return dict(
        crosses=int(move.sum()),
        complete=int((move & full).sum()),
        already_best=int((move & ~flips).sum()),
        protected=int((locked & flips).sum()),
        remaining=int(remaining.sum()),
        up=int((remaining & decision).sum()),
        down=int((remaining & ~decision).sum()),
        overlap=overlaps,
    )


def run():
    args = fr.cv.b.load_manifest()
    _, y, g, ids = args
    n = len(y)
    hashes, combo, fold, bill = load(args)
    (old, new), known, active, pay = estimates(args, fold)
    np.testing.assert_allclose(old[n:], bill, rtol=0, atol=1e-10, equal_nan=True)
    alt = combo.copy()
    alt[active] += 0.25 * (new[active] - old[active])
    base = (4 * combo[active] - old[active]) / 3
    assert ((base > 0) & (base < 1)).all()
    equal(alt[active] >= 0.5, 0.75 * base + 0.25 * new[active] >= 0.5)
    move = (combo >= 0.5) != (alt >= 0.5)
    standalone = (old >= 0.5) != (new >= 0.5)
    decision = alt >= 0.5
    hist = history(args, known, active, pay, standalone, move, decision)
    roster = test(ids[n:], standalone[n:], move[n:], decision[n:], np.isin(np.arange(n, len(g)), pay))
    delta = rx.po.paired(y, slice(None), combo[:n], alt[:n])
    rows = [rx.po.paired(y, fold == k, combo[:n], alt[:n]) for k in range(5)]
    stats = {}
    for key, groups in (("orders", g[:n]), ("block", (g[:n] - 1) // 128)):
        metrics, _ = fr.cv.up.sleep_propensity.assess(y, groups, [(combo[:n], alt[None, :n])], ["route"])
        stats[key] = metrics["route"]
    equal(delta["net"], sum(z["net"] for z in rows))
    keep = min(stats["orders"]["net"][1], hist["order_ci"][0], roster["remaining"]) > 0
    print(delta, hist, roster, flush=True)
    summary = dict(
        protocol=PROTOCOL,
        sources=hashes,
        local=delta,
        folds=rows,
        stats=stats,
        historical=hist,
        incumbent="59879182",
        test=roster,
        advance=bool(keep),
        limits="Same development passengers as the eight previous partitions. Historical paths approximate the missing votes and cover 3558/3568 eligible queries. Test comparisons use only available predictions.",
    )
    (me.REPORT / "route_blend.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
