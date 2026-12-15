"""Check incremental edits in five disjoint populations around a fixed down-only candidate."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d14 import deck_upward as du
from experiments.local_d15 import extended_vote as ev
from experiments.local_d15.extended_vote import fr, kv, sv, me, equal

PROTOCOL = "2c3fa6ef"
CELLS = (0, 1, 2, 3, 5)
SEED = 20270221
DRAWS = 10000


def bank(x, g, ids):
    data, pay, rows, service = fr.pc.inputs(x, g)
    pos, _, arrays = fr.lin.design(x, g, ids)
    equal(pay, pos)
    partial = fr.pc.partial_design(x, g, data, pay, rows, service)
    for _, _, w, _, _ in partial[-1]:
        np.testing.assert_allclose(w[0].sum(1), 1, atol=1e-10, rtol=0)
    return pay, arrays, rows, partial, *fr.cv.up.pooled_states.design(x, g)


def estimates(context, t, q, labels, aligned):
    pay, arrays, rows, partial, tariff, features = context
    train = np.flatnonzero(np.isin(pay, t))
    held = np.flatnonzero(np.isin(pay, q))
    ask = np.isin(rows, q)
    assert len(labels) == len(t) and np.all(np.diff(t) > 0) and np.all(np.diff(q) > 0)

    def outcome(idx):
        loc = np.searchsorted(t, idx)
        equal(t[loc], idx)
        return labels[loc]

    blank = np.empty(0, int)
    theta = fr.lin.coefficients(train, blank, arrays, outcome(pay[train]), blank, "separate")
    known, masked = fr.pc.predict(theta, arrays, held, partial, ask, np.full(len(rows), np.nan))
    bills = np.full(len(q), np.nan)
    i = np.r_[pay[held], rows[ask]]
    slots = np.searchsorted(q, i)
    equal(q[slots], i)
    bills[slots] = np.r_[known, masked[0]]
    equal(np.isfinite(bills).sum(), len(slots))
    tr = np.flatnonzero(np.isin(tariff, t))
    read = np.flatnonzero(np.isin(tariff, q))
    where = np.searchsorted(q, tariff[read])
    equal(q[where], tariff[read])
    pool = fr.cv.up.pooled_states.fit(features, tr, read, outcome(tariff[tr]), "joint")[0]
    align = aligned[where]
    assert np.isfinite(align).all()
    price = np.full(len(q), np.nan)
    price[where] = np.where(np.minimum(align, pool) >= 0.6, (align + pool) / 2, np.nan)
    return price, bills


def final_score(raw, ranked, food, delta, price, bills):
    stages = dict(ranked=ranked, food_density=food)
    p = fr.ss.assemble(stages, raw, price, delta, bills)[-1]
    odds = food / (1 - food) * np.exp(delta)
    alt = odds / (1 + odds)
    take = (ranked < 0.5) & (raw[0] < 0.5) & (raw[1] < 0.5) & (odds < 1) & np.isfinite(price)
    alt[take] = price[take]
    valid = np.isfinite(bills)
    alt[valid] += 0.25 * (bills[valid] - alt[valid])
    np.testing.assert_allclose(p, alt, atol=1e-12, rtol=0)
    equal(p >= 0.5, alt >= 0.5)
    return p


def region(k, t, q, ids, y, cell, digest):
    path = ev.OUT.parent / PROTOCOL / f"region{k}.npz"
    train = t[cell[t] == 3]
    rows = q[cell[q] == 3]
    with np.load(path) as z:
        for key, val in dict(
            train=train,
            rows=rows,
            ids=ids[rows],
            labels=y[train],
            seed=441,
            checkpoint=fr.cv.b.WEIGHT,
            digest=digest,
        ).items():
            equal(z[key], val)
        assert np.all((z["p"] > 0) & (z["p"] < 1))
        return z["p"], dict(train=len(train), rows=len(rows), peak_mib=float(z["peak"]), sha256=me.sha(path))


def test(args, cell, context):
    x, y, g, ids = args
    n = len(y)
    name, real, proxy, keep, earth, ranked, final = ev.test_reference(args, cell, False)
    v = ev.rv.ma.original(name)
    tr, q = np.arange(n), np.arange(n, len(ids))
    eta, raw, _ = sv.layers("full", ids, y, tr, q)
    inner = ev.et.refits(None, "test", *args, np.zeros(len(q), int), raw)
    with np.load(fr.cv.up.ar.OUT / "test.npz") as p:
        equal(p["ids"], ids)
        equal(p["labels"], y)
        align = p["scores"][1]
    new, checked = region(-1, tr, q, ids, y, cell, fr.cv.up.ar.tables(x, g)[1])
    equal(new, align[cell[q] == 3])
    price, bills = estimates(context, tr, q, y, align)
    print("test", np.isfinite(price).sum(), np.isfinite(bills).sum(), checked, flush=True)
    with np.load(fr.CACHE) as s:
        equal(s["ids"], name)
        plain = ev.decision(eta, v, np.stack([s[k] for k in ev.et.STAGES]), inner)
        equal(plain[~earth], proxy[~earth])
        for key, a in (("price", price), ("bill_estimate", bills)):
            np.testing.assert_allclose(a, s[key], rtol=0, atol=1e-10, equal_nan=True)
        comb = final_score(raw, s["ranked"], s["food_density"], s["shift"], price, bills)
        np.testing.assert_allclose(comb, s["combined"], rtol=0, atol=1e-10)
        equal(comb >= 0.5, final)
    parent = json.loads((me.REPORT / "extended_full.json").read_text())
    path = ev.ROOT / parent["packet"]["file"]
    assert me.sha(path) == parent["packet"]["sha256"]
    file = pd.read_csv(path)
    equal(file.PassengerId, name)
    base = real & ~(earth & real & proxy & ~keep & ranked & ~final)
    equal(file.Transported, base)
    equal([keep.sum(), (real != base).sum(), ((real != final) & ~earth).sum()], [34, 75, 176])
    return (name, real, base, proxy, keep, ranked, final), checked


def history(args, cell, context):
    x, y, g, ids = args
    n = len(y)
    tag, _, kind, _ = du.signature(*args)
    equal(kind, cell)
    meta = json.loads((me.REPORT / "extended_stage.json").read_text())["folds"]
    proxy, ranked, final = np.zeros((3, n), bool)
    fold = np.full(n, -1)
    records = []
    with np.load(du.PLAIN) as bank:
        for key, v in tag.items():
            equal(bank[key], v)
        equal(bank["cols"], 19)
        for k in range(5):
            t, q = sv.get_rows(f"fold{k}")
            assert not np.intersect1d(g[t], g[q]).size and (fold[q] < 0).all()
            size = len(q)
            fold[q] = k
            path = ev.OUT / f"stage{k}.npz"
            assert me.sha(path) == meta[k]["sha256"]
            with np.load(path) as z, np.load(sv.CACHE / f"same_vote_fold{k}.npz") as s:
                equal(z["t"], t)
                equal(z["u"][:size], q)
                equal(s["ids"], ids[q])
                equal(s["labels"], y[t])
                for key in ("stages", "inner", "ranked"):
                    equal(z[key][..., :size], s[key])
                votes = me.mf.forecasts(k, ids, t, q, y[t]) >= 0.5
                proxy[q] = ev.decision(z["eta"], votes, s["stages"], s["inner"])
                ranked[q] = s["ranked"] >= 0.5
                aligned = np.full(size, np.nan)
                equal(q[cell[q] < 3], bank[f"q{k}"])
                aligned[cell[q] < 3] = bank[f"p{k}"]
                more, meta_region = region(k, t, q, ids, y, cell, tag["digest"])
                records.append(meta_region)
                aligned[cell[q] == 3] = more
                equal(np.isfinite(aligned), cell[q] < 4)
                price, bills = estimates(context, t, q, y[t], aligned)
                score = final_score(s["raw"], s["ranked"], s["stages"][-1], z["shift"][:size], price, bills)
                final[q] = score >= 0.5
                print("restored", k, size, np.isfinite(bills).sum(), flush=True)
    use = cell[:n] != 4
    known = use & (fold >= 0)
    missing = use & (fold < 0)
    equal([known.sum(), missing.sum()], [6895, 21])
    return (proxy, ranked, final, fold, known, missing), records


def samples(g, mat, rng):
    _, ix = np.unique(g, return_inverse=True)
    packed = np.zeros((ix.max() + 1, mat.shape[1] * mat.shape[2]), int)
    np.add.at(packed, ix, mat.reshape(len(ix), -1))
    u, c = np.unique(packed, axis=0, return_counts=True)
    draws = rng.multinomial(len(packed), c / len(packed), DRAWS) @ u
    return np.vstack([packed.sum(0), draws]).reshape(-1, *mat.shape[1:])


def scores(a, b):
    fixed, harmed, missing = a.transpose(2, 0, 1)
    both, only = b.transpose(2, 0, 1)
    lost = ev.md.deduction(fixed + harmed, only, both + only, fixed)

    def interval(z):
        s = z.sum(1)
        return [int(s[0]), *np.quantile(s[1:], [0.025, 0.975]).round(4).tolist()]

    return dict(
        raw=interval(fixed - harmed),
        lost=interval(lost),
        uncovered=interval(missing),
        matched=interval(fixed - harmed - missing - lost),
    )


def evaluate(y, g, cell, held, live, *, audit_only=False):
    n = len(y)
    proxy, ranked, final, fold, use, missing = held
    name, real, base, other, keep, first, last = live
    eligible = use & (ranked != final) & (proxy == ranked)
    target = (cell[n:] != 4) & ~keep & (first != last) & (first == other)
    train = []
    test = []
    rows = []
    counts = []
    for c in CELLS:
        h = use & (cell[:n] == c)
        r = cell[n:] == c
        counts.append(
            dict(
                cell=c,
                known=int(h.sum()),
                missing=int((missing & (cell[:n] == c)).sum()),
                before=int(((proxy == y) & h).sum()),
                combined=int(((final == y) & h).sum()),
                test=int(r.sum()),
                different=int(((other != real) & r).sum()),
            )
        )
        for d in [False, True]:
            active = cell[:n] == c
            a = eligible & active & (final == d)
            ok = y == d
            m = target & r & (last == d)
            train.append(np.column_stack([a & ok, a & ~ok, missing & active & ~ok]))
            test.append(np.column_stack([m & (other == real), m & (other != real)]))
            rows.append((c, "up" if d else "down"))
    equal(np.sum(train, axis=(0, 2)), eligible | missing)
    equal(np.sum(test, axis=(0, 2)), target)
    rng = np.random.default_rng(SEED)
    a = samples(g[:n], np.stack(train, axis=1), rng)
    b = samples(g[n:], np.stack(test, axis=1), rng)
    results = {}
    for key, d in [("down", False), ("up", True), ("both", None)]:
        cols = slice(None) if d is None else slice(int(d), None, 2)
        h = eligible if d is None else eligible & (final == d)
        move = target & (other == real)
        if d is not None:
            move &= last == d
        gains = np.where(final[h] == y[h], 1, -1)
        by_fold = np.bincount(fold[h], weights=gains, minlength=5).astype(int)
        x, z = a[:, cols], b[:, cols]
        pooled = scores(x.sum(1, keepdims=True), z.sum(1, keepdims=True))
        separated = scores(x, z)
        equal(
            [int((gains > 0).sum()), int((gains < 0).sum()), int(move.sum())],
            [*x[0, :, :2].sum(0), z[0, :, 0].sum()],
        )
        equal(by_fold.sum(), pooled["raw"][0])
        equal(pooled["uncovered"][0], missing.sum() if d is None else (missing & (y != d)).sum())
        results[key] = dict(
            folds=by_fold.tolist(),
            changed=int(move.sum()),
            orders=len(np.unique(g[n:][move])),
            pooled=pooled,
            separated=separated,
        )
        print(key, by_fold, move.sum(), pooled["matched"], separated["matched"], flush=True)
        if key == "down":
            assert not (move & ((real != base) | keep)).any()
            out = base & ~move
            equal(base.astype(int) - out, move)
            equal(out[keep], real[keep])
            promote = (
                min(by_fold) >= 0 and min(pooled["matched"][1], separated["matched"][1]) > 0 and move.any()
            )
            packet = kv.archive(
                name, out, bool(promote and not audit_only), output=ev.OUT.parent / PROTOCOL / "more_down.csv"
            )
    return dict(
        coverage=counts,
        rows=rows,
        train_columns=["fixed", "harmed", "missing_risk"],
        test_columns=["common", "simulated_only"],
        train=a[0].tolist(),
        test=b[0].tolist(),
        results=results,
        packet=packet,
        advance=packet["saved"],
    )


def run():
    args, cell, _ = ev.stage.roster()
    x, y, g, ids = args
    context = bank(x, g, ids)
    live, ref = test(args, cell, context)
    held, records = history(args, cell, context)
    report = dict(
        protocol=PROTOCOL,
        seed=SEED,
        draws=DRAWS,
        region_test=ref,
        region_folds=records,
        **evaluate(y, g, cell, held, live),
        limits="Only the incremental rule outside the Earth nonpayer cohort is evaluated. Historical continuous predictions use the simulated Mitra vote. Matching bounds assume transfer of disagreement rates, and all missing possible harms are deducted. Uses repeatedly examined development data. No uploads or leaderboard labels.",
    )
    (me.REPORT / "other_down.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
