"""Retrospective union of the two cabin rules, with independent per-row accounting."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import cabin_agreement as ca

cw, fs, ps, cv, rb = ca.cw, ca.fs, ca.ps, ca.cv, ca.rb
PROTOCOL = "8cdcbb05"
NAMES = ("union", "down", "up")


def predict(r, g, y, inputs, plans):
    scores = cw.oc.predict(r, g, y, plans, inputs)[0][[0, 5]]
    active = (scores >= 0.5) != (r >= 0.5)
    a, b = scores
    both = active.all(0)
    chosen = np.where(
        both, np.where(abs(a - 0.5) < abs(b - 0.5), a, b), np.where(active[0], a, np.where(active[1], b, r))
    )
    moved = (chosen >= 0.5) != (r >= 0.5)
    cv.equal(moved, active.any(0))
    cv.equal(moved.astype(int) + both, active.sum(0))
    return np.stack([chosen, np.minimum(r, chosen), np.maximum(r, chosen)]), scores


def history(args, cell, z, inputs):
    _, y, g, ids = args
    n = len(y)
    f = z["fold"]
    r = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    test = np.arange(n, len(g))
    plans = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(5)]
    out, scores = predict(r, g, y, inputs, plans + [(np.arange(n), test)])
    allowed, veto = cw.anchors(args, cell, z, r, inputs[0])
    hist = cw.replay(g, y, f, z, r, out, allowed, veto, NAMES, [])
    old = rb.report("cabin_width")["history"]["variants"]
    common = rb.report("cabin_agreement")["history"]["variants"]["pair"]
    for mode, metrics in hist["variants"]["union"].items():
        for key in ("original", "restored"):
            for label in ("fixed", "harmed", "folds"):

                def counts(record):
                    return np.array(record[mode][key][label])

                cv.equal(
                    counts(old["fixed"]) + counts(old["fixed_include"]),
                    np.array(metrics[key][label]) + counts(common),
                )
    before = r[n:] >= 0.5
    take = (before != (out[0, n:] >= 0.5)) & allowed[0, n:]
    pred = test[take]
    base = (scores[:, n:] >= 0.5) != before
    cv.equal(take, base.any(0) & allowed[0, n:])
    reduced = [predict(r, g, y, inputs, [(t, test)])[0][0, pred] for t, _ in plans]
    counts = ((np.stack(reduced) >= 0.5) != (r[pred] >= 0.5)).sum(0)
    hist.update(changed=ids[pred].tolist(), support=counts.tolist(), down=(out[0, pred] < 0.5).tolist())
    return hist


def run():
    args, cell, panels, folds, combined, pooled, sources, z = cw.references()
    x, y, g, ids = args
    n = len(y)
    inputs = cw.oc.an.design(x, g, ids, cell)
    earlier = rb.report("cabin_agreement")
    assert earlier["protocol"] == ca.PROTOCOL
    parts = []
    for name, f, r in zip(panels, folds, combined, strict=True):
        plans = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f)]
        out, scores = predict(r, g, y, inputs, plans)
        rows = ca.overlap(y, r, scores)
        assert rows == earlier["overlap"][name]
        direct = ps.po.paired(y, slice(None), r, out[0])
        for key in ("fixed", "harmed"):
            cv.equal(direct[key], sum(pair[key] for pair in rows.values()))
        parts.append((r, out))
    result = ps.evaluate(args, folds, panels, parts, NAMES)
    test = np.where(cell[:n] == 4, parts[0][1], pooled)
    joint, _ = predict(
        pooled,
        g,
        y,
        inputs,
        [(np.flatnonzero(folds[0] != k), np.flatnonzero(folds[0] == k)) for k in np.unique(folds[0])],
    )
    cv.equal(test, joint)
    paired = {key: ps.po.paired(y, slice(None), pooled, v) for key, v in zip(NAMES, test, strict=True)}
    intervals = {
        key: cv.up.sleep_propensity.assess(y, u, [(pooled, test)], NAMES)[0]
        for key, u in (("orders", g[:n]), ("blocks", (g[:n] - 1) // 128))
    }
    hist = history(args, cell, z, inputs)
    row = hist["variants"]["union"]["replace"]
    stable = (
        bool(hist["support"])
        and min(hist["support"]) >= 4
        and all(min(row[k]["folds"]) >= 0 for k in ("original", "restored"))
    )
    for key in ("orders", "blocks"):
        stable &= row[key][1] > 0 and min(intervals[key]["union"][k][1] for k in ("net", "log_gain")) > 0
    result.update(
        protocol=PROTOCOL,
        methods=NAMES,
        panels=panels,
        sources=sources,
        pooled=paired,
        intervals=intervals,
        repeated=fs.ub.jc.repeated(y, g, parts),
        history=hist,
        selected=bool(stable and result["advance"]),
        limits="The union was chosen after observing the overlap in development. No independent confirmation. Five reduced fits update only the cabin coefficients on the submission roster.",
    )
    print(paired, row, hist["support"])
    (cv.REPORT / "cabin_union.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
