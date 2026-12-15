"""Find the shared and exclusive flips of two equally scoring cabin rules."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import cabin_gradient as cg

cw, fs, ps, cv, rb = cg.cw, cg.fs, cg.ps, cg.cv, cg.rb
PROTOCOL = "63121ec0"
NAMES = ("pair", "down", "up", "selected", "logistic", "all")


def predict(g, y, age, r, plans, design):
    X, blocks, inputs = design
    prior = cw.predict(g, y, r, inputs, age, plans)[0]
    contrast = cg.predict(X, blocks, inputs[0], g, y, r, plans)[0][cg.NAMES.index("threshold")]
    scores = np.vstack([prior[-2:], prior[3], contrast])

    def cross(rows):
        v = scores[rows]
        new = np.where(r >= 0.5, v.max(0), v.min(0))
        change = (new >= 0.5) != (r >= 0.5)
        cv.equal(change, ((v >= 0.5) != (r >= 0.5)).all(0))
        return np.where(change, new, r)

    both = cross([0, 1])
    out = np.stack(
        [
            both,
            np.minimum(r, both),
            np.maximum(r, both),
            cross([0, 1, 2]),
            cross([0, 1, 3]),
            cross([0, 1, 2, 3]),
        ]
    )
    return out, scores


def overlap(y, r, scores):
    a, b = (scores[:2] >= 0.5) != (r >= 0.5)
    parts = (a & b, a & ~b, ~a & b)
    correct = (r >= 0.5) == y
    return {
        key: dict(fixed=int(sum(v & ~correct)), harmed=int(sum(v & correct)))
        for key, v in zip(("common", "outer_only", "wide_only"), parts, strict=True)
    }


def legacy(args, cell, z, age, design):
    _, y, g, ids = args
    n = len(y)
    f = z["fold"]
    r = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    test = np.arange(n, len(g))
    plans = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(5)]
    out, scores = predict(g, y, age, r, plans + [(np.arange(n), test)], design)
    allowed, veto = cw.anchors(args, cell, z, r, design[2][0])
    for source, keys, bank in [
        ("cabin_width", ("fixed", "fixed_include", "top_include"), scores[:3]),
        ("cabin_gradient", ("threshold",), scores[3:]),
    ]:
        prior = rb.report(source)["history"]["variants"]
        repeat = cw.replay(g, y, f, z, r, bank, allowed, veto, keys, [])["variants"]
        assert repeat == {k: prior[k] for k in keys}
    hist = cw.replay(g, y, f, z, r, out, allowed, veto, NAMES, [])
    base = allowed[0, n:] & (r[n:] < 0.5)
    full = (allowed[0, n:] & (out[:, n:] < 0.5)) != base
    trials = []
    for t, _ in plans:
        alt, _ = predict(g, y, age, r, [(t, test)], design)
        trials.append((allowed[0, n:] & (alt[:, n:] < 0.5)) != base)
    votes = np.stack(trials).sum(0)
    detail = {}
    for k, key in enumerate(NAMES):
        stats = hist["variants"][key]["replace"]["formal"]
        cv.equal(full[k].sum(), stats["extra"] + stats["cancelled"])
        active = test[full[k]]
        detail[key] = dict(
            changed=ids[active].tolist(),
            support=votes[k, full[k]].tolist(),
            additional_in_reduced=((np.stack(trials)[:, k]) & ~full[k]).sum(1).tolist(),
        )
    hist["reduced"] = detail
    return hist


def run():
    args, cell, panels, folds, combined, pooled, sources, z = cw.references()
    x, y, g, ids = args
    n = len(y)
    design = cg.design(args, cell)
    age = x.Age.to_numpy(float)
    parts = []
    rows = {}
    old = rb.report("joined_cabins")
    for j, (name, f, r) in enumerate(zip(panels, folds, combined, strict=True)):
        plans = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f)]
        out, scores = predict(g, y, age, r, plans, design)
        parts.append((r, out))
        rows[name] = overlap(y, r, scores)
        if j == 0:
            chosen = cell[:n] == 4
            full = np.where(chosen, out, pooled)
            controls = np.where(chosen, scores, pooled)
            rows["pooled"] = overlap(y, pooled, controls)
            for key, v in zip(("opposite", "all_three"), controls[:2], strict=True):
                assert ps.po.paired(y, slice(None), pooled, v) == old["pooled"][key]
        for i, key in enumerate(("opposite", "all_three")):
            for k in ("fixed", "harmed"):
                cv.equal(
                    rows[name]["common"][k] + rows[name][("outer_only", "wide_only")[i]][k],
                    old["order"][key][k][j],
                )
    result = ps.evaluate(args, folds, panels, parts, NAMES)
    paired = {key: ps.po.paired(y, slice(None), pooled, v) for key, v in zip(NAMES, full, strict=True)}
    intervals = {
        key: cv.up.sleep_propensity.assess(y, u, [(pooled, full)], NAMES)[0]
        for key, u in (("orders", g[:n]), ("blocks", (g[:n] - 1) // 128))
    }
    hist = legacy(args, cell, z, age, design)
    row = hist["variants"]["pair"]["replace"]
    votes = hist["reduced"]["pair"]["support"]
    stable = (
        bool(votes) and min(votes) >= 4 and all(min(row[k]["folds"]) >= 0 for k in ("original", "restored"))
    )
    for key in ("orders", "blocks"):
        stable &= row[key][1] > 0 and min(intervals[key]["pair"][k][1] for k in ("net", "log_gain")) > 0
    result.update(
        protocol=PROTOCOL,
        methods=NAMES,
        panels=panels,
        sources=sources,
        pooled=paired,
        intervals=intervals,
        overlap=rows,
        repeated=fs.ub.jc.repeated(y, g, parts),
        history=hist,
        selected=bool(stable and result["advance"]),
        limits="Post-selection comparison. Smaller training sets change the cabin correction only; the base formal forecasts stay fixed. Test targets unknown.",
    )
    print(rows["pooled"], row, hist["reduced"]["pair"])
    (cv.REPORT / "cabin_agreement.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
