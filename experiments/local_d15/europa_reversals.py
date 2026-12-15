"""Locate the corrections still available after the existing ensemble votes."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import route_blend as rb
from experiments.local_d15 import europa_delta as ed
from experiments.local_d15.europa_delta import et, ac, po, fr, equal

PROTOCOL = "daece8f4"
MODES = ("individual", "both", "frozen")


def changed(pred, old):
    before, after, group, fixed = pred >= 0.5
    rev = before != after
    subset = np.stack([rev, rev & (after == group), rev & (after == fixed)])
    return subset & (after != (old >= 0.5))


def audit(ref, pred, y):
    new = pred[1] >= 0.5
    flipped = (pred[0] >= 0.5) != new
    right = new == y
    m = changed(pred, ref)
    covered = flipped & ~m[0]
    assert not (covered & (new != (ref >= 0.5))).any()

    def compare(w, r):
        return np.stack([(w & r).sum(-1), (w & ~r).sum(-1)], axis=-1)

    total = compare(flipped, right)
    prior = compare(covered, right)
    additional = compare(m, right)
    equal(total, prior + additional[0])
    shift = ed.apply(ref, pred)[0] >= 0.5
    move = (ref >= 0.5) != shift
    group = np.stack([move & flipped & (new == shift), move & flipped & (new != shift), move & ~flipped])
    equal(group.sum(0), move)
    odds = compare(group, shift == y)
    equal(odds.sum(0), compare(move, shift == y))
    return dict(native=total.tolist(), covered=prior.tolist(), extra=additional.tolist(), odds=odds.tolist())


def old_panels(args, i, query, test, designs):
    x, y, g, ids = args
    n = len(y)
    sha, combo, fold, _ = rb.load(args)
    target = i[query]
    pred = np.full((4, len(target)), np.nan)
    for k, t, q, extra in rb.me.plans(ids[:n]):
        equal(np.flatnonzero(fold == k), np.sort(np.r_[q, extra]))
        tr = np.flatnonzero(np.isin(i, t))
        ask = np.flatnonzero(fold[target] == k)
        assert not np.intersect1d(g[i[tr]], g[target[ask]]).size
        pred[:, ask] = ed.estimate(designs, tr, query[ask], y[i[tr]])
    assert np.isfinite(pred).all()
    before = combo[target]
    diff = changed(pred, before) * np.where((pred[1] >= 0.5) == y[target], 1, -1)
    nets = [np.bincount(fold[target], weights=a, minlength=5).astype(int).tolist() for a in diff]
    info = dict(sources=sha, net=nets, **audit(before, pred, y[target]))
    train = np.flatnonzero(i < n)
    assert not np.intersect1d(g[i[train]], g[i[test]]).size
    p = ed.estimate(designs, train, test, y[i[train]])
    names, actual = fr.four_choice.scored()
    equal(names, ids[n:])
    q = i[test] - n
    assert ed.roster(ids[n:], q, p) == rb.report("europa_delta")["test"]
    cases = {"combined": combo[n:], "official": actual}
    for key in ("extended_full", "personal_party"):
        entry = rb.report(key)["packet"]
        path = rb.ev.ROOT / entry["file"]
        assert rb.me.sha(path) == entry["sha256"]
        packet = pd.read_csv(path)
        equal(packet.PassengerId, names)
        cases[key] = packet.Transported.to_numpy()
    out = {}
    rev = (p[0] >= 0.5) != (p[1] >= 0.5)
    for name, ref in cases.items():
        choice = changed(p, ref[q])
        out[name] = dict(
            proposed=int(rev.sum()),
            already=int((rev & ~choice[0]).sum()),
            up=(choice & (p[1] >= 0.5)).sum(1).tolist(),
            down=(choice & (p[1] < 0.5)).sum(1).tolist(),
        )
    return info, out


def run():
    args = et.cv.b.load_manifest()
    _, y, g, ids = args
    n = len(y)
    i, h, designs, _ = ed.inputs(args)
    query = np.flatnonzero((i < n) & (h == 2))
    test = np.flatnonzero((i >= n) & (h == 2))
    target = i[query]
    yy, gg, p, names, folds, sha = po.load()
    equal(y, yy)
    equal(g[:n], gg)
    inv = np.unique(gg, return_inverse=True)[1]
    parts = []
    details = {}
    prior = rb.report("europa_delta")
    equal(names, prior["panels"])
    assert prior["sources"] == sha
    for j, (name, f, ref) in enumerate(zip(names, folds, p, strict=True)):
        z = ed.panel(i, designs, np.flatnonzero(i < n), query, f[inv], g, y)
        record = audit(ref[target], z, y[target])
        details[name] = record
        for k, b in (("orders", np.sum(record["odds"], axis=0)), ("native", record["native"])):
            prev = prior[k]["individual"]
            equal(b, [prev["fixed"][j], prev["harmed"][j]])
        mask = changed(z, ref[target])
        result = np.tile(ref, (len(MODES), 1))
        result[:, target] = np.where(mask, z[1].clip(1e-12, 1 - 1e-12), ref[target])
        parts.append((ref, result))
        print(name, record, flush=True)
    hist, official = old_panels(args, i, query, test, designs)
    print(hist, official, flush=True)

    def evaluate(groups):
        return et.cv.up.sleep_propensity.assess(y, groups, parts, MODES)[0]

    stats, blocks = evaluate(gg), evaluate((gg - 1) // 128)
    for j, k in enumerate(MODES):
        for r, field in enumerate(("fixed", "harmed")):
            equal([a["extra"][j][r] for a in details.values()], stats[k][field])
        equal(sum(hist["net"][j]), np.subtract(*hist["extra"][j]))
    counts = ac.unanimous(y, g, ids, folds[-1, inv], parts[-2:], MODES)
    c = counts["individual"]
    test_edits = sum(official["extended_full"][k][0] for k in ("up", "down"))
    ok = (
        min(a["individual"]["net"][1] for a in (stats, blocks)) > 0
        and min(hist["net"][0]) >= 0
        and min(np.subtract(stats["individual"]["fixed"], stats["individual"]["harmed"])[-2:]) > 0
        and min(np.subtract(c["repaired"], c["broken"])) > 0
        and test_edits > 0
    )
    report = dict(
        protocol=PROTOCOL,
        sources=sha,
        modes=MODES,
        columns=["fixed", "harmed"],
        odds_rows=["same_reversal", "opposite_reversal", "no_reversal"],
        details=details,
        orders=stats,
        blocks=blocks,
        consensus=counts,
        historical=hist,
        test=official,
        advance=bool(ok),
        limits="The available historical comparison is the held combined model. The official test comparison measures forecast disagreement only.",
    )
    (et.cv.REPORT / "europa_reversals.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
