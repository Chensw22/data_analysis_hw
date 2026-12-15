"""Recalculate the pooled decisions using Owen's T function and independent order weights."""

import json
import numpy as np
from scipy.special import owens_t, ndtri
from threadpoolctl import threadpool_limits
from experiments.local_d15 import threshold_dependence as td, payer_pool as pp

nr, fs, cv, ps = pp.nr, pp.fs, pp.cv, pp.ps
PROTOCOL = "f3580b97"


def cumulative(u, v, r):
    out = u * v
    live = (u > 0) & (u < 1) & (v > 0) & (v < 1)
    x, y = ndtri(u[live]), ndtri(v[live])
    s = np.sqrt(1 - r * r)
    p = (u[live] + v[live]) / 2
    regular = (x != 0) & (y != 0)
    a, b = x[regular], y[regular]
    p[regular] -= owens_t(a, (b / a - r) / s) + owens_t(b, (a / b - r) / s) + 0.5 * (a * b < 0)
    p[~regular] = 0.5 * np.where(x == 0, v[live], u[live])[~regular] + owens_t((x + y)[~regular], r / s)
    out[live] = p
    return out


def independent(values):
    a, b, w, baseline = values
    pos, neg = [a + cumulative(b, w, r) - cumulative(a, w, r) for r in (0.75, -0.75)]
    # Intersect the susceptible interval [a,b] with [0,w] or [1-w,1].
    same = a + np.maximum(0, np.minimum(b, w) - a)
    mirror = a + np.maximum(0, b - np.maximum(a, 1 - w))
    return np.stack([baseline, pos, neg, same, mirror])


def recalculate(args, cell, names, folds, ref, z, result):
    x, y, g, ids = args
    pay = ps.lin.design(x, g, ids)[0]
    rows = pay[pay < len(y)]
    ix = np.searchsorted(z["paid"], rows)
    cv.equal(z["paid"][ix], rows)
    bank = np.tile(ref, (1 + len(td.NAMES), 1, 1))
    max_err = 0.0
    for j, name in enumerate(names):
        v = z["dev"][1, j][:, ix]
        test = independent(v)
        max_err = max(max_err, float(abs(test - td.probabilities(v)).max()))
        fitted = np.array(result["fits"][name])
        fitted /= fitted.sum(2, keepdims=True)
        w = fitted[folds[j, rows]]
        mixture = (w[:, 0] * test[:3].T).sum(1)
        local = (w[np.arange(len(w)), 1 + (cell[rows] == 2)] * test[:3].T).sum(1)
        alt = np.vstack([mixture, test[1:], local])
        rest = (4 * z["panels"][1, j, rows] - v[3]) / 3
        raw = (3 * rest + alt) / 4
        upper = np.minimum(v[1], raw)
        new = np.maximum(np.where(cell[rows] == 1, v[0], 0), upper)
        bank[1:, j, rows] = new.clip(1e-12, 1 - 1e-12)
    assert max_err < 5e-11
    for i, name in enumerate(td.NAMES):
        expected = result["order"][name]
        hit = (bank[i + 1] >= 0.5) == y
        before = (ref >= 0.5) == y
        cv.equal((hit & ~before).sum(1), expected["fixed"])
        cv.equal((before & ~hit).sum(1), expected["harmed"])
    return bank, max_err


def run():
    args, cell, names, folds, ref, sources, z = fs.references()
    x, y, g, ids = args
    n = len(y)
    old = fs.rb.report("threshold_dependence")
    assert old["protocol"] == td.PROTOCOL
    bank, err = recalculate(args, cell, names, folds, ref, z, old)
    near = nr.neighbors(x, g, cell, n)
    W, drop, _ = nr.weights(folds, g, near, n)
    local = []
    max_weight = 0.0
    for scores in bank:
        pay, check, _, m, truth, digest = pp.verify(ids, g, cell, folds, near, W[:, 0], scores)
        cv.equal(truth, y)
        max_weight = max(m, max_weight)
        local.append(check)
    sources["official_training"] = digest

    def apply(w):
        return np.where(pay, np.einsum("ijk,kj->ik", bank, w), bank[:, 0])

    local = np.stack(local)
    np.testing.assert_allclose(local, apply(W[:, 0]), atol=1e-11, rtol=0)
    uniform = apply(W[:, 4])
    omitted = np.stack([apply(drop[:, j]) for j in range(len(names))])
    counts = ((ref >= 0.5) != y).sum(0)
    buckets = [counts == 0, counts == 1, (counts > 1) & (counts < 9), counts == 9]

    def outcomes(t):
        correct = (t >= 0.5) == y
        return correct[..., 1:, :].astype(int) - correct[..., :1, :].astype(int)

    d, u, o = map(outcomes, (local, uniform, omitted))
    assert not (d[:, ~pay]).any()
    stats = {}
    for j, name in enumerate(td.NAMES):
        for key, p in (("near64", local), ("uniform", uniform)):
            score = ps.po.paired(y, slice(None), p[0], p[j + 1])
            prior = old["pooled"][key][name]
            for measure in ("before", "after", "fixed", "harmed", "net"):
                cv.equal(score[measure], prior[measure])
            assert abs(score["log_gain"] - prior["log_gain"]) < 0.0002
        gain = d[j] > 0
        loss = d[j] < 0
        stats[name] = dict(
            score=ps.po.paired(y, slice(None), local[0], local[j + 1]),
            fixed=[int(gain[m].sum()) for m in buckets],
            harmed=[int(loss[m].sum()) for m in buckets],
            uniform_same_fixed=int((gain & (u[j] > 0)).sum()),
            uniform_same_harmed=int((loss & (u[j] < 0)).sum()),
            leave_net=o[:, j].sum(1).tolist(),
            leave_changes=abs(o[:, j]).sum(1).tolist(),
            stable_fixed=int((gain & (o[:, j] > 0).all(0)).sum()),
            stable_harmed=int((loss & (o[:, j] < 0).all(0)).sum()),
        )
        print(name, stats[name], flush=True)
    overlap = {
        key: (v.astype(int) @ v.T).tolist()
        for key, v in (("fixed", d > 0), ("harmed", d < 0), ("changed", d != 0))
    }
    pairs = [(local[0], local[1:])]
    intervals = {}
    for tag, unit in (("orders", g[:n]), ("blocks", (g[:n] - 1) // 128)):
        out, _ = cv.up.sleep_propensity.assess(y, unit, pairs, td.NAMES)
        intervals[tag] = {key: s["net"] for key, s in out.items()}
    report = dict(
        protocol=PROTOCOL,
        sources=sources,
        max_owen_error=err,
        max_weight_error=max_weight,
        panels=names,
        methods=td.NAMES,
        miss_counts=["0", "1", "2-8", "9"],
        summary=stats,
        overlap=overlap,
        intervals=intervals,
        limits="Prior weights rounded to six decimals and renormalized. The observed splits and controls are not an independent test.",
    )
    (cv.REPORT / "threshold_pool.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
