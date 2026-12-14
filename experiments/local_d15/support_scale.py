"""Evaluate nested sixths and twelfths with all calibration, cabin and bill fits isolated by order."""

import json
import sys
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import (
    combined_neighbors as cn,
    curve as cv,
    linear_location as lin,
    partial_charge as pc,
    restored_neighbors as rn,
    twelvefold as tw,
)
from experiments.local_d15.inner_size import paired


def extras(x, y, g, ids, fold):
    """Estimate the log-odds adjustment and the stand-alone bill estimate on each held order."""
    n = len(y)
    cell = cv.at.profiles(x, g)[0]
    registered = x.Deck.notna().to_numpy(bool)
    fixed, _ = rn.recover(x, ids)
    pairs = list(zip(*(rn.material(frame, g, cell, registered) for frame in (x, fixed)), strict=True))
    data, bank, rows, service = pc.inputs(x, g)
    rows = rows[rows < n]
    pay, _, arrays = lin.design(x, g, ids)
    cv.equal(bank, pay)
    design = pc.partial_design(x, g, data, pay, rows, service)
    for _, _, w, _, _ in design[-1]:
        np.testing.assert_allclose(w[0].sum(1), 1, atol=1e-10, rtol=0)
    full = np.flatnonzero(pay < n)
    covered = np.zeros(n, bool)
    covered[np.r_[pay[full], rows]] = True
    assert len(full) == 3200 and len(rows) == 368 and covered.sum() == 3568
    shift, bills = np.full((2, n), np.nan)
    blank = np.array([], int)
    for k, (train, query, teacher) in enumerate(rn.signed_tariff.teachers("new", x, y, g, ids, fold)):
        cv.equal(train, np.flatnonzero(fold != k))
        cv.equal(query, np.flatnonzero(fold == k))
        assert not np.intersect1d(g[train], g[query]).size
        shift[query] = rn.offsets(pairs, train, query, y[train], teacher)[0][0]
        t = full[fold[pay[full]] != k]
        q = full[fold[pay[full]] == k]
        ask = fold[rows] == k
        cv.equal(pay[t], np.intersect1d(train, pay))
        cv.equal(np.sort(np.r_[pay[q], rows[ask]]), query[covered[query]])
        parameters = lin.coefficients(t, blank, arrays, y[pay[t]], blank, "separate")
        known, estimated = pc.predict(parameters, arrays, q, design, ask, np.full(len(rows), np.nan))
        bills[pay[q]] = known
        bills[rows[ask]] = estimated[0]
    cv.equal(np.isfinite(bills), covered)
    assert np.isfinite(shift).all() and not shift[~registered[:n]].any()
    return shift, bills


def assemble(stages, raw, price, shift, bills):
    def mix(p):
        return np.where(np.isfinite(bills), 0.75 * p + 0.25 * bills, p)

    prior = cv.upgrade(stages, raw, price)
    adjusted = expit(logit(stages["food_density"]) + shift)
    neighbor = cv.upgrade(dict(ranked=stages["ranked"], food_density=adjusted), raw, price)
    neighbor = np.where(shift == 0, prior, neighbor)
    pred = np.stack([prior, mix(prior), neighbor, mix(neighbor)])
    assert ((pred > 0) & (pred < 1)).all()
    return pred


def reference(x, y, g, ids, base, fold):
    path = cv.OUT / "replay.npz"
    sha = json.loads((cv.REPORT / "sixfold.json").read_text())["sha256"]
    assert cv.b.sha256(path) == sha
    with np.load(path) as z:
        cv.equal(z["ids"], ids[: len(y)])
        cv.equal(z["fold"], fold)
        raw, price = z["bases"][1], z["price"][1]
        stages = {key: z[key] for key in cv.replay.CHECKPOINTS}
    extra = extras(x, y, g, ids, fold)
    pred = assemble(stages, raw, price, *extra)
    ref, eligible, names = cn.combine(x, y, g, ids, base)
    cv.equal(eligible, np.isfinite(extra[1]))
    record = json.loads((cv.REPORT / "combined_neighbors.json").read_text())
    cv.equal(record["panels"], names)
    cv.equal(record["correct"], ((ref >= 0.5) == y).sum(2))
    np.testing.assert_allclose(pred, ref[:, -1], atol=1e-10, rtol=0)
    cv.equal(pred >= 0.5, ref[:, -1] >= 0.5)
    diff = float(np.abs(pred - ref[:, -1]).max())
    print("confirmed all six-fold stages", ((pred >= 0.5) == y).sum(1), "max error", diff, flush=True)
    return raw, price, stages, extra, pred, ref[-1], diff, sha


def analyze(y, g, fold, cell, refs, oldst, newst, old, new, variants):
    n = len(y)
    p, q = old[-1], new[-1]
    hit = (refs >= 0.5) == y
    cv.equal(hit[-1], (p >= 0.5) == y)
    common, stable = ~hit.any(0), hit.all(0)
    assert common.sum() == 895
    predictions = dict(twelve=q, **variants, equal_mix=(p + q) / 2)
    stats, _ = cv.up.sleep_propensity.assess(
        y, g, [(p, np.stack(list(predictions.values())))], list(predictions)
    )

    def profile(mask):
        return dict(n=int(mask.sum()), **paired(y, mask, p, q))

    by_fold = [profile(fold % 6 == k) for k in range(6)]
    by_cell = [profile(cell[:n] == k) for k in range(6)]
    by_history = dict(all_wrong=profile(common), all_right=profile(stable), mixed=profile(~(common | stable)))
    stages = {k: paired(y, slice(None), oldst[k], newst[k]) for k in cv.replay.CHECKPOINTS}
    stages.update({k: paired(y, slice(None), a, b) for k, a, b in zip(cn.NAMES, old, new, strict=True)})
    main = stages["combined"]
    for group in [by_fold, by_cell, list(by_history.values())]:
        for name in ("fixed", "harmed", "net", "before", "after"):
            assert sum(row[name] for row in group) == main[name]
    assert main["net"] == stats["twelve"]["net"][0]
    return dict(
        accuracy_pct=round(100 * main["after"] / n, 5),
        needed_to_98=int(np.ceil(0.98 * n) - main["after"]),
        interval_order=["total", "lower", "upper"],
        orders=stats,
        stages=stages,
        by_old_fold=by_fold,
        by_cell=by_cell,
        by_history=by_history,
        common_errors=int(common.sum()) - by_history["all_wrong"]["fixed"],
        folds=[
            dict(
                train=int((fold != k).sum()),
                orders=len(np.unique(g[:n][fold != k])),
                held=int((fold == k).sum()),
            )
            for k in range(12)
        ],
    )


def run(check):
    x, y, g, ids, base = cv.at.inputs()
    n = len(y)
    f = tw.folds(g, n)
    oldraw, oldprice, oldst, oldextra, old, refs, diff, sha = reference(x, y, g, ids, base, f % 6)
    if check:
        return
    cell = cv.at.profiles(x, g)[0]
    digest = cv.up.ar.tables(x, g)[1]
    raw, aligned, peak, retained = cv.read_bases(x, y, g, ids, f, cell, digest, out=tw.OUT, source=cv.OUT)
    price = cv.price_signal(y, g, f, aligned, cv.up.pooled_states.design(x, g))
    extra = extras(x, y, g, ids, f)
    newst = cv.replay.crossfit(x, y, g, ids, f, raw)
    new = assemble(newst, raw, price, *extra)
    # Only held-out predictions enter each call to replay.predict. Both component fits omit the query.
    variants = {}
    for name, part, bases, prices, extras_fit in [
        ("bases_only", f % 6, raw, oldprice, oldextra),
        ("post_only", f, oldraw, price, extra),
    ]:
        intermediate = cv.replay.crossfit(x, y, g, ids, part, bases)
        variants[name] = assemble(intermediate, bases, prices, *extras_fit)[-1]
    summary = analyze(y, g, f, cell, refs, oldst, newst, old, new, variants)
    path = tw.OUT / "replay.npz"
    np.savez_compressed(
        path,
        ids=ids[:n],
        fold=f,
        bases=np.stack(raw),
        price=price,
        retained=retained,
        shift=extra[0],
        bill_estimate=extra[1],
        previous=refs,
        **newst,
        **dict(zip(cn.NAMES, new, strict=True)),
        **variants,
    )
    report = dict(
        protocol=tw.PROTOCOL,
        seed=cv.SEED,
        source_sha256=sha,
        weight=cv.b.WEIGHT,
        sixfold_replay_max_error=diff,
        peak_worker_mib=peak,
        regional_retained_mean=round(float(retained.mean()), 3),
        regional_size=2048,
        cache=str(path.relative_to(cv.b.ROOT)),
        sha256=cv.b.sha256(path),
        **summary,
        limits="Paired fixed predictions on reused development data. Twelve folds refine six folds. Bases include the global pair, routing and Earth payers. Post-processing includes the price gate, neighbors and bills. No test outcomes or public scores.",
    )
    (cv.REPORT / "twelvefold.json").write_text(json.dumps(report, indent=2) + "\n")
    print(summary["stages"]["combined"], summary["by_history"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        run("--check" in sys.argv)
