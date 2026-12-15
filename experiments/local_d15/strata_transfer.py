"""Check a price-density update while retaining the original Europa deck correction."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import europa_delta as ed, nearby_rosters as nr, source_strata as ss

fs, ps, cv = nr.fs, nr.ps, nr.cv
PROTOCOL = "224c3f52"
NAMES = ("both", "after_only", "intercept", "log_ratio", "quarter")


def designs(args):
    _, _, g, ids = args
    src = fs.rb.report("source_strata")
    assert src["europa_density"] and src["protocol"] == ss.PROTOCOL
    assert src["sha256"] == ss.gp.sha256(ss.CACHED)
    i, h, base, _ = ed.inputs(args)
    with np.load(ss.CACHED) as z:
        cv.equal(z["ids"], ids)
        cv.equal(z["groups"], g)
        low, high = z["ratios"][:, i]
    active = h == 2
    cv.equal(low[~active], high[~active])
    np.testing.assert_allclose(low[active] * 0.3, base[0][-2][active, -1], atol=1e-10, rtol=0)
    delta = high - low
    assert np.isfinite(delta).all()
    before, after = base[:2]

    def shifted(a, intercept=False):
        A, F, L, Z, V = a
        D = Z.copy()
        if not intercept:
            D[:, -1] += 0.3 * delta
        return A, F, L, D, V + delta

    return i, h, [before, after, shifted(before), shifted(after), shifted(before, True), shifted(after, True)]


def predict(design, plans, y, g, old, ref):
    i, h, options = design
    t = np.flatnonzero((h == 2) & np.isin(i, np.concatenate([q for _, q in plans])))
    target = i[t]
    pred = np.full((len(options), len(t)), np.nan)
    for bank, q in plans:
        train = np.flatnonzero(np.isin(i, bank))
        ask = np.flatnonzero(np.isin(target, q))
        assert not np.intersect1d(g[i[train]], g[q]).size and np.isnan(pred[:, ask]).all()
        assert max(bank) < len(y)
        for j, a in enumerate(options):
            _, theta = ed.et.sp.fit([v[train] for v in a], y[i[train]])
            pred[j, ask] = ed.et.prob(theta, [v[t[ask]] for v in a])
    assert np.isfinite(pred).all()

    def change(b, c):
        switch = ((pred[b] >= 0.5) != (pred[c] >= 0.5)) & ((pred[c] >= 0.5) != (old[target] >= 0.5))
        return np.where(switch, pred[c].clip(1e-12, 1 - 1e-12), old[target])

    np.testing.assert_allclose(change(0, 1), ref[target], rtol=0, atol=1e-9)
    cv.equal(change(0, 1) >= 0.5, ref[target] >= 0.5)
    after, new = pred[[1, 3]].clip(1e-7, 1 - 1e-7)
    delta = logit(new) - logit(after)
    out = np.tile(ref, (len(NAMES), 1))
    out[:, target] = np.stack(
        [
            change(2, 3),
            change(0, 3),
            change(4, 5),
            expit(logit(ref[target]) + delta),
            expit(logit(ref[target]) + 0.25 * delta),
        ]
    )
    assert ((out > 0) & (out < 1)).all()
    return out, target


def pooled(x, y, g, cell, folds, parts, methods=NAMES):
    n = len(y)
    near = nr.neighbors(x, g, cell, n)
    W = nr.weights(folds, g, near, n)[0]
    bank = np.stack([np.vstack([r, p]) for r, p in parts])
    result = {}
    for j, name in ((0, "near64"), (4, "uniform")):
        pool = np.einsum("ijk,ki->jk", bank, W[:, j])
        values = np.where(cell[:n] < 4, pool, bank[0])
        cv.equal(int(((values[0] >= 0.5) == y).sum()), 7538)
        result[name] = {
            m: ps.po.paired(y, slice(None), values[0], p) for m, p in zip(methods, values[1:], strict=True)
        }
    return result


def run():
    args, cell, names, folds, ref, sources, z = fs.references()
    x, y, g, ids = args
    n = len(y)
    old = ps.references()[4]
    design = designs(args)
    parts = []
    for name, f, b, r in zip(names, folds, old, ref, strict=True):
        plans = [(np.flatnonzero(f != j), np.flatnonzero(f == j)) for j in np.unique(f)]
        out, target = predict(design, plans, y, g, b, r)
        cv.equal(len(target), 944)
        parts.append((r, out))
        print(name, ps.po.paired(y, slice(None), r, out[0]), flush=True)
    stats = ps.evaluate(args, folds, names, parts, NAMES)
    combined = pooled(x, y, g, cell, folds, parts)
    b = fs.rb.load(args)[1]
    r = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    pred, test = predict(design, [(np.arange(n), np.arange(n, len(g)))], y, g, b, r)
    cv.equal(len(test), 420)
    fresh = pred[:, test] >= 0.5
    rev = fresh != (r[test] >= 0.5)
    formal = dict(
        eligible=len(test),
        up=(rev & fresh).sum(1).tolist(),
        down=(rev & ~fresh).sum(1).tolist(),
        additional_vs_best=(rev & (fresh != z["best"][test - n])).sum(1).tolist(),
    )
    sources["source_strata"] = fs.rb.report("source_strata")["sha256"]
    stats.update(
        protocol=PROTOCOL,
        sources=sources,
        methods=NAMES,
        panels=names,
        pooled=combined,
        formal=formal,
        repeated=fs.ub.jc.repeated(y, g, parts),
        coverage=fs.vt.coverage(args, folds[-2], ref, parts),
        limits="Fixed same-price deck correction. No model uses the query order for fitting. The test comparison concerns decisions only.",
    )
    print(combined["near64"]["both"], formal, flush=True)
    (cv.REPORT / "strata_transfer.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
