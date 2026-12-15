"""Replay the deck-only route fit across all booking splits and archived voting paths."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import panel_overlap as po, route_within as rw, track_replay as tr
from experiments.local_d15.route_within import cv, dt, lin

PROTOCOL = "1c12d4f1"
RULES = ("separate", "also_shared", "up", "down")


def changed(pay, options, t, q, g, labels):
    assert len(t) == len(labels) and not np.intersect1d(g[t], g[q]).size
    a, b = [np.flatnonzero(np.isin(pay, s)) for s in (t, q)]
    ix = np.searchsorted(t, pay[a])
    cv.equal(t[ix], pay[a])
    empty = np.array([], int)
    old, new, shared = [
        lin.fit(a, b, empty, arrays, labels[ix], empty, "separate")[0] >= 0.5 for arrays in options
    ]
    any_change = old != new
    return (
        pay[b],
        new,
        np.stack([any_change, any_change & (new == shared), any_change & new, any_change & ~new]),
    )


def comparisons(y, g, p, new):
    correct = (p >= 0.5) == y
    right = (new >= 0.5) == y
    parts = list(zip(p, new[:, None], strict=True))
    result = {}
    ok = True
    for key, sub in (("other_six", parts[:6]), ("all", parts)):
        result[key] = {}
        for label, groups in (("orders", g), ("blocks", (g - 1) // 128)):
            stats, passed = cv.up.sleep_propensity.assess(y, groups, sub, ["separate"])
            result[key][label] = stats["separate"]
            ok &= passed
    summary = dict(
        before=correct.sum(1).tolist(),
        after=right.sum(1).tolist(),
        net=(right.sum(1) - correct.sum(1)).tolist(),
        missed_all=int((~correct.any(0)).sum()),
        fixed_among_missed=right[:, ~correct.any(0)].sum(1).tolist(),
        harmed_among_unanimous=(~right[:, correct.all(0)]).sum(1).tolist(),
        pooled=po.paired(y, slice(None), p.mean(0), new.mean(0)),
    )
    return dict(**summary, **result), ok


def native_score(y, active, old, alt):
    # A saturated probability can be exactly one. Compute the observed class first.
    labels = y[active]
    before, after = [s[active] for s in (old, alt)]
    a, b = [np.where(labels, p, 1 - p) for p in (before, after)]
    assert min(a.min(), b.min()) > 0
    ref, new = [(p >= 0.5) == labels for p in (before, after)]
    return dict(
        before=int(ref.sum()),
        after=int(new.sum()),
        fixed=int((new & ~ref).sum()),
        harmed=int((~new & ref).sum()),
        net=int(new.sum() - ref.sum()),
        log_gain=round(float(np.log(b / a).sum()), 5),
    )


def panels(args, pay, options, prev):
    x, y, g, ids = args
    yy, gg, p, names, folds, hashes = po.load()
    n = len(y)
    cv.equal(yy, y)
    cv.equal(gg, g[:n])
    order = np.unique(gg, return_inverse=True)[1]
    _, bank, partial, _ = dt.ft.pc.inputs(x, g)
    cv.equal(bank, pay)
    complete = pay[pay < n]
    partial = partial[partial < n]
    active = np.isin(np.arange(n), np.r_[complete, partial])
    assert (len(complete), len(partial), active.sum()) == (3200, 368, 3568)
    new = p.copy()
    native = []
    before = json.loads((cv.REPORT / "combined_neighbors.json").read_text())["correct"][2]
    for j, (name, ref, fold) in enumerate(zip(names, p, folds, strict=True)):
        old, alt = [dt.ft.update_bill(x, y, g, fold[order], pay, arrays) for arrays in options[:2]]
        for m in (old, alt):
            cv.equal(np.isfinite(m), active)
        native.append(native_score(y, active, old, alt))
        no_bill = ref.copy()
        no_bill[active] = (4 * ref[active] - old[active]) / 3
        assert ((no_bill > 0) & (no_bill < 1)).all()
        if j < 7:
            cv.equal(((no_bill >= 0.5) == y).sum(), before[j])
        else:
            with np.load(po.tw.OUT / "replay.npz") as z:
                np.testing.assert_allclose(no_bill, z["neighbors"], rtol=0, atol=1e-10)
        new[j, active] += 0.25 * (alt[active] - old[active])
        direct = 0.75 * no_bill[active] + 0.25 * alt[active]
        np.testing.assert_allclose(new[j, active], direct, rtol=0, atol=1e-12)
        cv.equal(new[j, active] >= 0.5, direct >= 0.5)
        print(name, po.paired(y, active, ref, new[j]), flush=True)
    cv.equal(p[:, ~active], new[:, ~active])
    stats, ok = comparisons(y, gg, p, new)
    for key in ("fixed", "harmed", "by_split_log_gain"):
        cv.equal(stats["all"]["orders"][key][-2:], prev["stats"]["separate"][key])
    cv.equal([z["net"] for z in native[-2:]], prev["native"]["separate"]["net_by_split"])
    return dict(names=names, sources=hashes, stats=stats, native=native), ok


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    pay, _, arrays = lin.design(x, g, ids)
    prev = json.loads((cv.REPORT / "route_within.json").read_text())
    assert prev["protocol"] == rw.PROTOCOL and prev["order"][:3] == ["separate", "base", "shared"]
    options, details = rw.variants(x, g, pay, arrays)
    for key in ("random", "block"):
        cv.equal(details[key]["final"], prev["details"][key]["final"])
    result, ok = panels(args, pay, options, prev)
    context = pay, options[:3]
    hist = tr.replay(args, context, changed, RULES)
    test = tr.coverage(args, context, changed, RULES)
    for key in ("eligible", "native", "local_covered", "fixed_both", "harmed_either"):
        assert hist["separate"][key] == hist["up"][key] + hist["down"][key]
    main = hist["separate"]
    passed = ok and min(main["order_ci"][0], main["price_ci"][0], test["separate"]["remaining"]) > 0
    report = dict(
        protocol=PROTOCOL,
        route_protocol=rw.PROTOCOL,
        **result,
        incumbent="59879182",
        historical=hist,
        test=test,
        advance=bool(passed),
        limits="The panels share passengers with each other and with historical development folds. Archived paths cover 3191 of 3200 complete training bills. No test outcomes are available.",
    )
    (cv.REPORT / "route_replay.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
