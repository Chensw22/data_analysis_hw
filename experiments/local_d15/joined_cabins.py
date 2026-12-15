"""Rebuild the payer blend and audit a disjoint solo correction on current and legacy decisions."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import outer_cabins as oc, joined_bill as jb, bill_history as bh

fs, tr, ps, cv = oc.fs, oc.tr, oc.ps, oc.cv
rb, nr, tp = fs.rb, jb.nr, jb.tp
PROTOCOL = "f67c50eb"
CACHE = fs.ub.CACHE.parents[1] / PROTOCOL / "combined.npz"
NAMES = oc.NAMES


def rebuild(args, cell, panels, folds, ref, sources, z):
    x, y, g, ids = args
    n = len(y)
    expected = rb.report("joined_bill")
    assert expected["protocol"] == jb.PROTOCOL
    _, missing, post, _ = jb.aa.posteriors(args, cell, sources)
    _, age = jb.replay(args, cell, panels, folds, ref, sources, z, jb.aa.design(x, g), missing, post[0])
    pay = ps.lin.design(x, g, ids)[0]
    i = z["paid"]
    comp = np.isin(i, pay)
    result = []
    for j, (key, r, f) in enumerate(zip(panels, ref, folds, strict=True)):
        trial = jb.fb.panel(r, i, f[i], z["dev"][1, j], cell, comp)[0][0]
        update = jb.transfer(age[j], r, trial)
        assert ps.po.paired(y, slice(None), age[j], update) == expected["primary"][key]
        result.append(update)
    combined = np.stack(result)
    near = nr.neighbors(x, g, cell, n)
    w = nr.weights(folds, g, near, n)[0][:, 0]
    local = []
    for a in (age, combined):
        active, check, _, err, truth, digest = tp.pp.verify(ids, g, cell, folds, near, w, a)
        cv.equal(y, truth)
        direct = np.where(active, np.einsum("ij,ji->j", a, w), a[0])
        np.testing.assert_allclose(direct, check, atol=1e-11, rtol=0)
        cv.equal(direct >= 0.5, check >= 0.5)
        local.append(check)
    assert ps.po.paired(y, slice(None), *local) == expected["methods"]["confident"]["verified"]
    cv.equal(((local[1] >= 0.5) == y).sum(), 7547)
    sources["official_training"] = digest
    print("verified age and bill pools", err, flush=True)
    return combined, local[1]


def archive(ids, folds, combined, pooled):
    arrays = dict(ids=ids, folds=folds, combined=combined, pooled=pooled)
    if not CACHE.exists():
        CACHE.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(CACHE, **arrays)
    with np.load(CACHE) as data:
        for k, v in arrays.items():
            cv.equal(v, data[k])
    return dict(cache=str(CACHE.relative_to(rb.ev.ROOT)), sha256=rb.me.sha(CACHE))


def legacy(args, z, inputs, expected):
    _, y, g, ids = args
    n = len(y)
    cell = cv.at.profiles(args[0], g)[0]
    f = z["fold"]
    r = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    plans = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(5)]
    plans.append((np.arange(n), np.arange(n, len(g))))
    out, _ = oc.predict(r, g, y, plans, inputs)
    assert tr.formal(r[n:], out[:, n:], z) == expected["formal"]
    saved = rb.report("location_veto")["packet"]
    path = rb.ev.ROOT / saved["file"]
    assert rb.me.sha(path) == saved["sha256"]
    df = pd.read_csv(path)
    cv.equal(df.PassengerId, ids[n:])
    backup = df.Transported.to_numpy(bool)
    cv.equal((backup != z["best"]).sum(), 74)
    return {key: bh.stats(y, g, f, r, v, z, backup) for key, v in zip(NAMES, out, strict=True)}


def run():
    args, cell, panels, folds, ref, sources, z = fs.references()
    x, y, g, ids = args
    n = len(y)
    earlier = rb.report("outer_cabins")
    assert earlier["protocol"] == oc.PROTOCOL
    inputs = oc.an.design(x, g, ids, cell)
    target = inputs[0][:n] == 3
    cv.equal(target.sum(), 95)
    assert (np.bincount(g)[g[:n][target]] == 1).all() and (cell[:n][target] == 4).all()
    combined, pooled = rebuild(args, cell, panels, folds, ref, sources, z)
    np.testing.assert_allclose(combined[:, target], ref[:, target], atol=1e-13, rtol=0)
    cv.equal(pooled[target], combined[0, target])
    stored = archive(ids, folds, combined, pooled)
    parts = []
    for j, (start, f) in enumerate(zip(combined, folds, strict=True)):
        plans = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f)]
        out, _ = oc.predict(start, g, y, plans, inputs)
        cv.equal(out[:, ~target], np.tile(start[~target], (len(out), 1)))
        parts.append((start, out))
    result = ps.evaluate(args, folds, panels, parts, NAMES)
    for label in ("order", "block"):
        assert result[label] == earlier[label]
    trial = np.tile(pooled, (len(NAMES), 1))
    trial[:, target] = parts[0][1][:, target]
    paired = {key: ps.po.paired(y, slice(None), pooled, t) for key, t in zip(NAMES, trial, strict=True)}
    for k, key in enumerate(NAMES):
        h = earlier["pooled"]["perfect"][key]
        cv.equal([h["fixed"], h["harmed"]], [paired[key]["fixed"], paired[key]["harmed"]])
        assert abs(h["log_gain"] - paired[key]["log_gain"]) < 2.0e-5
    intervals = {}
    for label, v in (("orders", g[:n]), ("blocks", (g[:n] - 1) // 128)):
        intervals[label] = cv.up.sleep_propensity.assess(y, v, [(pooled, trial)], NAMES)[0]
    hist = legacy(args, z, inputs, earlier)
    result.update(
        protocol=PROTOCOL,
        panels=panels,
        methods=NAMES,
        sources=sources,
        **stored,
        pooled=paired,
        intervals=intervals,
        legacy=hist,
        selected=earlier["selected"] and hist[NAMES[0]]["supported"],
        limits="Adaptive selection. Solo nonpayers use the aligned four-fold forecast. The historical projections use common earlier labels and proxy votes. No outcomes from the submission roster.",
    )
    (cv.REPORT / "joined_cabins.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for key in (NAMES[0], "all_three"):
        print(key, paired[key], hist[key]["legacy"], hist[key]["formal"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
