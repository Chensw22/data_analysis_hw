"""Apply the preselected within-risk correction on top of age integration and check its stability."""

import json
import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import firm_bill as fb, joined_ages as ja

fs, tr, ps, cv = fb.fs, fb.tr, fb.ps, fb.cv
nr, tp, aa = ja.nr, ja.tp, ja.aa
PROTOCOL = "e2d4368e"
NAMES = fb.NAMES


def replay(args, cell, panels, folds, ref, sources, z, D, missing, post):
    x, y, g, ids = args
    n = len(y)
    threshold = fs.rb.report("threshold_dependence")
    assert threshold["protocol"] == tp.td.PROTOCOL
    base = tp.recalculate(args, cell, panels, folds, ref, z, threshold)[0][4]
    variants = ja.audit.refit(args, cell, panels, folds, base, sources, fs.rb.report("ticket_response"))[1:]
    ratio = np.ones_like(base)
    m = missing[:n]
    for j, f in enumerate(folds):
        for k in np.unique(f):
            t, q = np.flatnonzero(f != k), np.flatnonzero(m & (f == k))
            if len(q):
                ratio[j, q] = ja.adjust(*D, post, g, y, t, q)
    return base, ja.combine(base, variants, m, ratio)[4]


def transfer(p, ref, mods):
    updated = tr.shift(p, logit(mods) - logit(ref))
    a = p * (1 - ref) * mods
    b = (1 - p) * ref * (1 - mods)
    np.testing.assert_allclose(updated, a / (a + b), atol=2e-12, rtol=0)
    cv.equal(updated >= 0.5, a >= b)
    return updated


def formal(args, cell, z, sources, pay, D, missing, post, old):
    x, y, g, ids = args
    n = len(y)
    r = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    sel = z["rows"] >= n
    ask = z["rows"][sel]
    test, _ = fb.panel(r, ask, np.zeros(len(ask), int), z["full"][1][:, sel], cell, np.isin(ask, pay))
    assert tr.formal(r[n:], test[:, n:], z) == fs.rb.report("firm_bill")["formal"]
    i = pay[pay >= n]
    loc = np.searchsorted(z["rows"], i)
    cv.equal(z["rows"][loc], i)
    v = z["full"][1][:, loc]
    base = r.copy()
    raw = z["base"][1, i] + 0.25 * (tp.independent(v)[3] - v[3])
    base[i] = np.minimum(v[1], np.maximum(np.where(cell[i] == 1, v[0], 0), raw)).clip(1e-12, 1 - 1e-12)
    t, q = np.arange(n), np.arange(n, len(g))
    designs = tr.evidence(args, sources)[1]
    variant = tr.predict((D[0], designs), [(t, q)], cell, y, g, base)[0][1, q]
    ix = q[missing[q]]
    ratio = ja.adjust(*D, post, g, y, t, ix)
    variant[missing[q]] = tr.shift(base[ix], np.log(ratio))
    for key, val in tr.formal(r[q], variant[None], z).items():
        cv.equal(val[0], old["formal"]["vs_reference"][key][0])
    trial = transfer(variant, r[q], test[:, q])
    return dict(
        vs_joined=tr.formal(variant, trial, z),
        vs_reference=tr.formal(r[q], trial, z),
        distance_best=((trial >= 0.5) != z["best"]).sum(1).tolist(),
        original_distance=int(((variant >= 0.5) != z["best"]).sum()),
    )


def run():
    args, cell, panels, folds, ref, sources, z = fs.references()
    x, y, g, ids = args
    n = len(y)
    old = fs.rb.report("joined_ages")
    check = fs.rb.report("firm_bill")
    assert old["protocol"] == ja.PROTOCOL and check["protocol"] == fb.PROTOCOL
    assert all(check["pooled"][key][NAMES[0]]["net"] > 0 for key in ("positive", "perfect"))
    pay = ps.lin.design(x, g, ids)[0]
    _, missing, post, _ = aa.posteriors(args, cell, sources)
    D = aa.design(x, g)
    base, joined = replay(args, cell, panels, folds, ref, sources, z, D, missing, post[0])
    i = z["paid"]
    comp = np.isin(i, pay)
    parts = []
    for j, (f, r, start) in enumerate(zip(folds, ref, joined, strict=True)):
        out = fb.panel(r, i, f[i], z["dev"][1, j], cell, comp)[0]
        for key, v in zip(NAMES, out, strict=True):
            score = ps.po.paired(y, slice(None), r, v)
            for name in ("fixed", "harmed"):
                cv.equal(score[name], check["order"][key][name][j])
        parts.append((start, transfer(start, r, out)))
    near = nr.neighbors(x, g, cell, n)
    w, drop, _ = nr.weights(folds, g, near, n)
    bank = np.concatenate([joined[None], np.stack([v for _, v in parts], axis=1)])
    checked = []
    outside = []
    err = 0.0
    for model in bank:
        active, one, other, diff, truth, digest = tp.pp.verify(ids, g, cell, folds, near, w[:, 0], model)
        cv.equal(truth, y)
        checked.append(one)
        outside.append(np.where(active, other, model[0]))
        err = max(err, diff)
    sources["official_training"] = digest

    def pool(model, weights):
        return np.where(active, np.einsum("ijk,kj->ik", model, weights), model[:, 0])

    local = np.stack(checked)
    np.testing.assert_allclose(local, pool(bank, w[:, 0]), atol=1e-11, rtol=0)
    cv.equal(local >= 0.5, pool(bank, w[:, 0]) >= 0.5)
    uniform = pool(bank, w[:, 4])
    for wgt, pred, tag in [(w[:, 0], local, "verified"), (w[:, 4], uniform, "uniform")]:
        previous = pool(base[None], wgt)[0]
        assert ps.po.paired(y, slice(None), previous, pred[0]) == old["methods"]["split_peers"][tag]
    cv.equal(((local[0] >= 0.5) == y).sum(), 7545)
    omitted = [pool(bank, drop[:, j]) for j in range(len(panels))] + [np.stack(outside)]
    shared = ((ref >= 0.5) != y).sum(0)

    def pairs(v, k, sel=slice(None)):
        return ps.po.paired(y, sel, v[0], v[k])

    record = {}
    for k, name in enumerate(NAMES, 1):
        row = pairs(local, k)
        change = [pairs(v, k)["net"] for v in omitted]
        record[name] = dict(
            verified=row,
            uniform=pairs(uniform, k),
            omission_net=change,
            shared_repairs=pairs(local, k, shared == 9)["fixed"],
            shared_harms=pairs(local, k, shared == 0)["harmed"],
            remaining=int(np.ceil(0.98 * n) - row["after"]),
        )
        print(name, row, change, flush=True)
    result = ps.evaluate(args, folds, panels, parts, NAMES)
    for label, group in (("bookings", g), ("regions", (g - 1) // 128)):
        result[label] = cv.up.sleep_propensity.assess(y, group[:n], [(local[0], local[1:])], NAMES)[0]
    result.update(
        protocol=PROTOCOL,
        sources=sources,
        omitted=[*panels, "new_sixfold_twelvefold"],
        weight_error=err,
        methods=record,
        order_names=NAMES,
        formal=formal(args, cell, z, sources, pay, D, missing, post[0], old),
        limits="Retrospective development selection. The formal comparison uses one complete training set, not nine independent training datasets. No test labels.",
    )
    (cv.REPORT / "joined_bill.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
