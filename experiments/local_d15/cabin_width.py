"""Select a cabin width and an age cutoff only on training bookings, then replay the actual veto."""

import json
import numpy as np
from scipy.special import logit, softmax
from threadpoolctl import threadpool_limits
from experiments.local_d15 import joined_cabins as jc, extended_vote as vote, native_support as ns

oc, fs, ps, cv, tr, rb = jc.oc, jc.fs, jc.ps, jc.cv, jc.tr, jc.rb
PROTOCOL = "e799fffc"
NAMES = ("average", "include", "top", "top_include", "both", "both_include", "fixed", "fixed_include")
CUT = np.arange(25, 61)
WINDOW = np.arange(2, 5)


def references():
    args, cell, panels, folds, ref, sources, z = fs.references()
    old = rb.report("joined_cabins")
    assert old["protocol"] == jc.PROTOCOL
    sources["combined"] = rb.me.sha(jc.CACHE)
    assert sources["combined"] == old["sha256"]
    with np.load(jc.CACHE) as cache:
        cv.equal(cache["ids"], args[3])
        cv.equal(cache["folds"], folds)
        combined = cache["combined"]
        pooled = cache["pooled"]
    y = args[1]
    cv.equal(((pooled >= 0.5) == y).sum(), 7547)
    cv.equal(pooled[cell[: len(y)] >= 4], combined[0, cell[: len(y)] >= 4])
    return args, cell, panels, folds, combined, pooled, sources, z


def fits(t, age, groups, D, y):
    # Each column corresponds to a nested sample of ages at or above a cutoff.
    active = (age[t, None] >= CUT).astype(float)
    X = np.cumsum(D[t, 1:], axis=1) / np.sqrt(WINDOW - 1)
    G = active.T @ (X * y[t, None])
    ss = active.T @ (X * X)
    for k in np.unique(groups[t]):
        use = groups[t] == k
        mask = active[use]
        total = mask.T @ X[use]
        mean = total / mask.sum(0).clip(min=1)[:, None]
        G -= mean * (mask.T @ y[t][use])[:, None]
        ss -= mean * total
    info = 0.25 * ss
    assert info.min() > -1.0e-10
    beta = G / (4 + info)
    logmass = 0.5 * (G * beta - np.log1p(info / 4))
    for row, col in ((20, 1), np.unravel_index(logmass.argmax(), logmass.shape)):
        i = t[active[:, row] == 1]
        u = D[i, 1 : col + 2].sum(1) / np.sqrt(col + 1)
        assert abs(beta[row, col] - oc.verify(u, y[i], groups[i])) < 1.0e-10
    p = softmax(np.r_[np.log(logmass.size), logmass.ravel()])
    return beta, p[1:].reshape(beta.shape), p[0], np.unravel_index(logmass.argmax(), logmass.shape)


def estimates(j, age, D, r, fit):
    b, mass, null, (i, k) = fit
    valid = age[j, None] >= CUT

    def update(U):
        x = U[:, None, :] / np.sqrt(WINDOW - 1)
        v = tr.shift(r[j, None, None], valid[:, :, None] * x * b)
        avg = null * r[j] + np.einsum("ijk,jk->i", v, mass)
        avg[~valid.any(1)] = r[j[~valid.any(1)]]
        return avg, v[:, i, k]

    u = np.cumsum(D[j, 1:], axis=1)
    a, c = update(u)
    d, e = update(u + D[j, :1])
    info = dict(
        cut=int(CUT[i]),
        width=int(WINDOW[k]),
        null=round(float(null), 6),
        w45=round(float(mass[20, 1]), 6),
        width3=round(float(mass[:, 1].sum()), 6),
    )
    return np.stack([a, d, c, e]), info


def predict(g, y, r, inputs, age, plans):
    band, side, c, D = inputs
    fixed = oc.predict(r, g, y, plans, inputs)[0][[0, 5]]
    group = oc.strata(c, D)
    out = np.tile(r, (6, 1))
    info = []
    for t, q in plans:
        assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
        t = t[band[t] > 0]
        both = fits(t, age, group, D, y)
        for s in (False, True):
            j = q[(band[q] > 0) & (side[q] == s)]
            train = t[side[t] != s]
            scores, entry = estimates(j, age, D, r, fits(train, age, group, D, y))
            mixed = estimates(j, age, D, r, both)[0][:2]
            info.append(entry)
            out[:, j] = np.vstack([scores, mixed])
    assert ((out > 0) & (out < 1)).all()
    return np.vstack([out, fixed]), info


def anchors(args, cell, z, r, band):
    x, y, g, ids = args
    n = len(y)
    i, f, _, down, proxy, _, last = vote.held(args, cell, False)
    sel = band[i] > 0
    cv.equal(f, z["fold"][i])
    cv.equal([down.sum(), (down & proxy).sum()], [249, 186])
    cv.equal(z["views"][:, i[sel]], np.tile(proxy[sel], (2, 1)))
    cv.equal(last[sel], r[i[sel]] >= 0.5)
    ranked = np.zeros(len(g), bool)
    for k, t, q, extra in vote.me.plans(ids[:n]):
        with np.load(vote.OUT / f"stage{k}.npz") as data:
            j = data["u"]
            live = band[j] > 0
            cv.equal(t, data["t"])
            cv.equal(ids[j], data["ids"])
            assert not np.intersect1d(g[t], g[j]).size
            eta = logit(data["stages"][-1]) + data["shift"]
            np.testing.assert_allclose(logit(r[j[live]]), eta[live], rtol=0, atol=1e-10)
            ranked[j[live]] = data["ranked"][live] >= 0.5
    cv.equal(down[sel], (ranked[i] & ~last)[sel])
    assert rb.me.sha(vote.fr.CACHE) == rb.report("full_roster")["sha256"]
    with np.load(vote.fr.CACHE) as data:
        cv.equal(ids[n:], data["ids"])
        take = band[n:] > 0
        cv.equal(data["combined"][take], r[n:][take])
        ranked[n:] = take & (data["ranked"] >= 0.5)
    veto = ns.checked("location_veto", 74, ids[n:], z["best"])
    packet = ns.checked("extended_full", 75, ids[n:], z["best"])
    cv.equal(veto[take], packet[take])
    allowed = ranked & z["views"]
    allowed[:, n:] &= z["best"] & ~z["locked"]
    cv.equal(allowed[:, n:] & (r[n:] < 0.5), np.tile(veto & take, (2, 1)))
    cv.equal((veto & take).sum(), 34)
    return allowed, veto


def legacy(args, cell, z, inputs, age):
    _, y, g, ids = args
    n = len(y)
    f = z["fold"]
    r = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    plans = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(5)]
    plans.append((np.arange(n), np.arange(n, len(g))))
    out, coefs = predict(g, y, r, inputs, age, plans)
    allowed, veto = anchors(args, cell, z, r, inputs[0])
    return replay(g, y, f, z, r, out, allowed, veto, NAMES, coefs)


def replay(g, y, f, z, r, out, allowed, veto, names, coefs):
    n = len(y)
    before = allowed & (r < 0.5)
    report = {}
    for key, p in zip(names, out, strict=True):
        after = allowed & (p < 0.5)
        record = {}
        for name, rule in (("replace", after), ("extra", after | before), ("cancel", after & before)):
            delta = rule.astype(int) - before
            gain = delta[:, :n] * (1 - 2 * y)
            assert (delta[0, n:] == delta[1, n:]).all()
            change = delta[0, n:]
            total = veto.astype(int) + change
            assert np.isin(total, [0, 1]).all()
            item = {}
            for tag, row in zip(("original", "restored"), gain, strict=True):
                by = np.bincount(f, weights=row).astype(int)
                cv.equal(by.sum(), row.sum())
                item[tag] = dict(
                    net=int(row.sum()), fixed=int(sum(row > 0)), harmed=int(sum(row < 0)), folds=by.tolist()
                )
            least = gain.min(0)
            item.update(
                orders=jc.bh.jd.interval(g[:n], least),
                blocks=jc.bh.jd.interval((g[:n] - 1) // 128, least),
                guarded=int(least[~z["blocked"]].sum()),
                formal=dict(
                    extra=int((change > 0).sum()),
                    cancelled=int((change < 0).sum()),
                    remaining=int(total.sum()),
                ),
            )
            record[name] = item
        for tag in ("original", "restored"):
            cv.equal(record["replace"][tag]["net"], sum(record[k][tag]["net"] for k in ("extra", "cancel")))
        report[key] = record
    return dict(variants=report, coefs=coefs, original_solo_downgrades=34)


def run():
    args, cell, panels, folds, combined, pooled, sources, z = references()
    x, y, g, ids = args
    n = len(y)
    age = x.Age.to_numpy(float)
    inputs = oc.an.design(x, g, ids, cell)
    parts = []
    coefs = {}
    old = rb.report("joined_cabins")
    for name, f, r in zip(panels, folds, combined, strict=True):
        plans = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f)]
        out, coefs[name] = predict(g, y, r, inputs, age, plans)
        parts.append((r, out))
    result = ps.evaluate(args, folds, panels, parts, NAMES)
    test = parts[0][1].copy()
    test[:, cell[:n] != 4] = pooled[cell[:n] != 4]
    paired = {key: ps.po.paired(y, slice(None), pooled, t) for key, t in zip(NAMES, test, strict=True)}
    for tag, orig in zip(NAMES[-2:], ("opposite", "all_three"), strict=True):
        assert paired[tag] == old["pooled"][orig]
        cv.equal(paired[tag]["after"], 7551)
        for key in ("order", "block"):
            assert result[key][tag] == old[key][orig]
    intervals = {
        key: cv.up.sleep_propensity.assess(y, unit, [(pooled, test)], NAMES)[0]
        for key, unit in (("orders", g[:n]), ("blocks", (g[:n] - 1) // 128))
    }
    history = legacy(args, cell, z, inputs, age)
    row = history["variants"][NAMES[0]]["replace"]
    stable = all(min(row[k]["folds"]) >= 0 for k in ("original", "restored"))
    for key in ("orders", "blocks"):
        stable &= row[key][1] > 0 and min(intervals[key][NAMES[0]][k][1] for k in ("net", "log_gain")) > 0
    result.update(
        protocol=PROTOCOL,
        methods=NAMES,
        panels=panels,
        coefs=coefs,
        pooled=paired,
        history=history,
        sources=sources,
        intervals=intervals,
        selected=bool(stable and result["advance"]),
        limits="Cutoff and width reselected within training orders. Target population chosen after development analyses. Two legacy proxy votes coincide for solo adults. No official targets.",
    )
    for k in NAMES:
        print(
            k,
            paired[k]["after"],
            history["variants"][k]["replace"]["orders"],
            history["variants"][k]["replace"]["formal"],
        )
    (cv.REPORT / "cabin_width.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
