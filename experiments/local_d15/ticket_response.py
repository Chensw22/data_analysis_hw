"""Test the masked age distributions in nested booking fits, with the transport labels isolated."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import booking3_eval as be
from experiments.local_d15 import threshold_pool as tp, ticket_ages as ta

fs, ps, cv, nr = tp.fs, tp.ps, tp.cv, tp.nr
PROTOCOL = "36144db2"
NAMES = ("source", "peers", "match", "full", "paid", "zero", "official", "ordered")


def evidence(args, sources):
    x, _, g, ids = args
    src = fs.rb.report("ticket_ages")
    assert src["protocol"] == ta.PROTOCOL and src["advance"]
    assert src["methods"] == list(ta.NAMES) and src["sha256"] == ta.ss.gp.sha256(ta.CACHE)
    sources["age_distributions"] = src["sha256"]
    with np.load(ta.CACHE) as a:
        cv.equal(ids, a["ids"])
        cv.equal(g, a["group"])
        p = a["p"]
    b = ta.band(x.Age.to_numpy(float))
    live = np.isfinite(p[0, :, 0])
    known = np.flatnonzero(live & (b < 5))
    prior = p[0]

    def make(a):
        match = np.zeros(len(g))
        i = known, b[known]
        match[known] = np.log((a[i] + 0.02) / (prior[i] + 0.02)).clip(-2, 2)
        d = 2 * np.where(live[:, None], a - prior, 0)
        return np.c_[match, d[:, 0] + d[:, 1], d[:, 4], d[:, 0]]

    A, B, C = map(make, p[[1, 3, 4]])
    obj = (A, A[:, 1:], A[:, :1], B, C)
    assert all(np.isfinite(m).all() and not m[~live].any() for m in obj)
    return live, obj


def shift(r, delta):
    return np.where(delta == 0, r, expit(logit(r) + delta))


def fit(D, y, p):
    h = (D.T * (p * (1 - p))) @ D + 16 * np.eye(D.shape[1])
    return np.linalg.solve(h, D.T @ (y - p))


def predict(design, plans, cell, y, g, ref):
    X, fields = design
    out = np.full((len(NAMES), len(ref)), np.nan)
    coeff = []
    for t, q in plans:
        assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
        assert np.isnan(out[:, q]).all()
        u = be.inner_teacher(X[t], g[t], y[t], np.arange(len(t)))
        beta = [fit(D[t], y[t], u) for D in fields]
        coeff.append(beta[0].round(7).tolist())
        a, b, c, d, e = [0.5 * (D[q] @ w) for D, w in zip(fields, beta, strict=True)]
        delta = np.stack([a, b, c, 2 * a, a * (cell[q] < 4), a * (cell[q] >= 4), d, e])
        cv.equal(delta[4] + delta[5], a)
        out[:, q] = shift(ref[q], delta)
    return out, coeff


def assess(args, cell, panels, folds, ref, z, parts, methods):
    x, y, g, ids = args
    n = len(y)
    result = ps.evaluate(args, folds, panels, parts, methods)
    result.update(
        repeated=fs.ub.jc.repeated(y, g, parts), coverage=fs.vt.coverage(args, folds[-2], ref, parts)
    )
    hits = (ref >= 0.5) == y
    missed = ~hits.any(0)
    right = hits.all(0)
    cv.equal(missed.sum(), 863)
    raw = np.stack([p for _, p in parts], axis=1)
    success = (raw >= 0.5) == y
    result["shared"] = {
        name: dict(
            ever_repaired=int(ok[:, missed].any(0).sum()),
            ever_broken=int((~ok[:, right]).any(0).sum()),
            always_repaired=int(ok[:, missed].all(0).sum()),
            always_broken=int((~ok[:, right]).all(0).sum()),
        )
        for name, ok in zip(methods, success, strict=True)
    }
    old = fs.rb.report("threshold_dependence")
    bank, _ = tp.recalculate(args, cell, panels, folds, ref, z, old)
    w = nr.weights(folds, g, nr.neighbors(x, g, cell, n), n)[0]
    delta = logit(raw) - logit(ref)
    pool = {}
    for label, j, k, count in (
        ("near64", 0, 0, 7538),
        ("uniform", 0, 4, 7538),
        ("positive", 2, 0, 7541),
        ("perfect", 4, 0, 7541),
    ):
        base = bank[j]
        alt = raw if j == 0 else shift(base, delta)
        values = np.concatenate([base[None], alt])
        out = np.where(cell[:n] < 4, np.einsum("ijk,kj->ik", values, w[:, k]), values[:, 0])
        cv.equal(((out[0] >= 0.5) == y).sum(), count)
        pool[label] = {
            name: ps.po.paired(y, slice(None), out[0], p) for name, p in zip(methods, out[1:], strict=True)
        }
    result["pooled"] = pool
    return result


def formal(r, pred, z):
    hit = pred >= 0.5
    flip = hit != (r >= 0.5)
    return dict(
        up=(flip & hit).sum(1).tolist(),
        down=(flip & ~hit).sum(1).tolist(),
        new_vs_best=(flip & (hit != z["best"])).sum(1).tolist(),
        protected=(flip & z["locked"]).sum(1).tolist(),
    )


def run():
    args, cell, panels, folds, ref, sources, z = fs.references()
    x, y, g, ids = args
    n = len(y)
    live, fields = evidence(args, sources)
    X = np.c_[be.inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)]
    parts = []
    weights = {}
    for name, f, r in zip(panels, folds, ref, strict=True):
        plans = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f)]
        out, weights[name] = predict((X, fields), plans, cell, y, g, r)
        assert ((out > 0) & (out < 1)).all()
        assert (out[:, ~live[:n]] == r[~live[:n]]).all()
        parts.append((r, out))
        print(name, ps.po.paired(y, slice(None), r, out[0]), flush=True)
    r = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    pred, weights["formal"] = predict((X, fields), [(np.arange(n), np.arange(n, len(g)))], cell, y, g, r)
    assert np.isfinite(pred[:, n:]).all()
    result = assess(args, cell, panels, folds, ref, z, parts, NAMES)
    result.update(
        protocol=PROTOCOL,
        sources=sources,
        panels=panels,
        methods=NAMES,
        main_coefficients=weights,
        eligible=dict(
            train=int(live[:n].sum()),
            test=int(live[n:].sum()),
            shared=int((live[:n] & ((ref >= 0.5) != y).all(0)).sum()),
        ),
        formal=formal(r[n:], pred[:, n:], z),
        limits="Outcome-free age probabilities. Label residuals fit on inner, group-disjoint training folds. Overlapping validation sets. No test outcomes.",
    )
    print(result["shared"], result["formal"], flush=True)
    (cv.REPORT / "ticket_response.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
