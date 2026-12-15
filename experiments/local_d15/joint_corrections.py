"""Audit the combination of two previously scored corrections, including their historical fit plans."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import conditional_rank as cr, cross_deck_replay as cd

ps, pr, cv = cr.ps, cr.pr, cr.cv
rb = ps.rb
PROTOCOL = "50a7b7e7"
METHODS = ("combined", "paid", "nonpayer")


def combine(base, paid, free):
    assert not ((paid != base) & (free != base)).any()
    joint = np.where(paid != base, paid, free)
    assert ((joint > 0) & (joint < 1)).all()
    return np.stack([joint, paid, free])


def repeated(y, g, parts):
    delta = np.stack([((p[0] >= 0.5) == y).astype(int) - ((b >= 0.5) == y) for b, p in parts])
    unique, inv = np.unique(g[: len(y)], return_inverse=True)
    gain = np.bincount(inv, weights=delta.mean(0))
    changes = (delta != 0).sum(0)
    return dict(
        n_bookings=len(unique),
        changed=int((changes > 0).sum()),
        orders=int(len(np.unique(g[: len(y)][changes > 0]))),
        counts=np.bincount(changes, minlength=10)[1:].tolist(),
        ever_fixed=int((delta > 0).any(0).sum()),
        ever_harmed=int((delta < 0).any(0).sum()),
        all_nine_fixed=int((delta > 0).all(0).sum()),
        all_nine_harmed=int((delta < 0).all(0).sum()),
        without_best=float(gain.sum() - gain.max()),
        mean_accuracy=float(np.mean([((p[0] >= 0.5) == y).mean() for _, p in parts])),
    )


def official(ids, base, pred):
    official_ids, scores = rb.fr.four_choice.scored()
    cv.equal(ids, official_ids)
    best = scores >= 0.5
    protect = best != (rb.ev.kv.late_transfer.official(ids) >= 0.5)
    cv.equal(protect.sum(), 34)
    packet = rb.report("location_veto")["packet"]
    path = rb.ev.ROOT / packet["file"]
    assert rb.me.sha(path) == packet["sha256"]
    table = pd.read_csv(path)
    cv.equal(ids, table.PassengerId)
    candidate = table.Transported.to_numpy(bool)
    cv.equal((best != candidate).sum(), 74)
    result = {}
    for name, new in zip(METHODS, pred, strict=True):
        flag = new >= 0.5
        flip = flag != (base >= 0.5)
        result[name] = dict(
            up=int((flag & flip).sum()),
            down=int((~flag & flip).sum()),
            changed=int(flip.sum()),
            already_best=int((flip & (flag == best)).sum()),
            already_candidate=int((flip & (flag == candidate)).sum()),
            protected=int((flip & protect).sum()),
            conflict_with_protected=int((flip & protect & (flag != best)).sum()),
            standalone_difference_from_best=int((flag != best).sum()),
            standalone_difference_from_candidate=int((flag != candidate).sum()),
        )
    return result


def predictions(args, data, extra, options, pay):
    _, y, g, ids = args
    n = len(y)
    hashes, base, f, bill = rb.load(args)
    info = rb.report("route_europa")
    path = rb.ev.ROOT / info["cache"]
    assert rb.me.sha(path) == info["sha256"]
    with np.load(path) as z:
        cv.equal(z["ids"], ids)
        ref = np.r_[z["historical"], z["full"]]
    (old, route), _, active, index = rb.estimates(args, f, options[:2])
    cv.equal(index, pay)
    np.testing.assert_allclose(old[n:], bill, atol=1e-10, rtol=0, equal_nan=True)
    (control, estimate), _, valid, index = rb.estimates(args, f, options[1:3])
    cv.equal(index, pay)
    cv.equal(control, route)
    cv.equal(active, valid)
    np.testing.assert_allclose(
        ref[active], base[active] + 0.25 * (route[active] - old[active]), atol=1e-12, rtol=0
    )
    paid = ref.copy()
    paid[active] += 0.25 * (estimate[active] - route[active])
    plans = []
    for k, t, q, rest in rb.me.plans(ids[:n]):
        cv.equal(np.flatnonzero(f == k), np.sort(np.r_[q, rest]))
        plans.append((t, np.r_[q, rest]))
    dev = cd.replay(data, extra, y, g, ref[:n], plans)[0][0]
    test = cd.replay(data, extra, y, g, ref[n:], [(np.arange(n), np.arange(len(g) - n))], n)[0][0]
    return ref, combine(ref, paid, np.r_[dev, test]), plans, hashes


def history(args, data, extra, options, pay):
    _, y, g, ids = args
    n = len(y)
    ref, pred, plans, hashes = predictions(args, data, extra, options, pay)
    report = {}
    for name, new in zip(METHODS, pred[:, :n], strict=True):
        stats = ps.po.paired(y, slice(None), ref[:n], new)
        stats["net_by_fold"] = [ps.po.paired(y, q, ref[:n], new)["net"] for _, q in plans]
        cv.equal(sum(stats["net_by_fold"]), stats["net"])
        report[name] = stats
    assert report["nonpayer"] == rb.report("cross_deck_replay")["historical"]["all_nonpayers"]
    reference = ref[:n]
    report["intervals"] = {}
    for name, unit in (("order", g[:n]), ("block", (g[:n] - 1) // 128)):
        intervals, _ = cv.up.sleep_propensity.assess(y, unit, [(reference, pred[:, :n])], METHODS)
        report["intervals"][name] = intervals["combined"]
    return report, official(ids[n:], ref[n:], pred[:, n:]), hashes


def run():
    args, names, folds, current, previous, fresh, digests = ps.references()
    x, y, g, ids = args
    pay, _, original = ps.lin.design(x, g, ids)
    options, deck = cr.study(x, g, pay, original)
    old = rb.report("conditional_rank")
    assert deck == old["deck"]
    bills = pr.replay(args, pay, options[:3], names, folds, current, previous, fresh)
    data, extra, masks = cd.extended(args)
    nonpayer = rb.report("cross_deck_replay")
    assert masks["sha256"] == nonpayer["masks"]
    parts = []
    for name, f, (ref, b) in zip(names, folds, bills, strict=True):
        splits = ((np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f))
        free = cd.replay(data, extra, y, g, ref, splits)[0][0]
        out = combine(ref, b[0], free)
        for key, a in zip((old, nonpayer), out[1:], strict=True):
            assert ps.po.paired(y, slice(None), ref, a) == key["primary"][name]
        parts.append((ref, out))
    result = ps.evaluate(args, folds, names, parts, METHODS)
    past, formal, hashes = history(args, data, extra, options, pay)
    after = np.array([v["after"] for v in result["primary"].values()])
    cv.equal(after[0], 7523)
    result["advance"] &= min(past["combined"]["net_by_fold"]) > 0 and past["combined"]["log_gain"] > 0
    result.update(
        protocol=PROTOCOL,
        sources=digests,
        masks=masks["sha256"],
        historical_sources=hashes,
        historical=past,
        formal=formal,
        panels=names,
        methods=METHODS,
        repeated=repeated(y, g, parts),
        coverage=pr.vt.coverage(args, folds[-2], current, parts),
        remaining_to_98=(int(np.ceil(0.98 * len(y))) - after).tolist(),
        limits="Post-hoc union of two known results on disjoint people. All panels reuse development outcomes. Formal predictions are unlabeled and do not measure leaderboard gains.",
    )
    print(result["repeated"], past, formal, result["advance"], flush=True)
    (cv.REPORT / "joint_corrections.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
