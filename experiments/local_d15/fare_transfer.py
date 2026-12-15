"""Refit the price gate and two-state bills at nested sixths and twelfths of the roster."""

import argparse
import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import deck_process as dp
from experiments.local_d15 import age_offsets, fare_shares as fs, support_scale as ss
from experiments.local_d15.support_scale import pc, lin, tw, cv

METHODS = ("both", "gate", "bills")
equal = cv.equal


def rates(g, ids, source=fs):
    name = source.__name__.split(".")[-1]
    report = json.loads((cv.REPORT / f"{name}.json").read_text())
    assert report["protocol"] == source.PROTOCOL
    assert report["pass_density"] and cv.b.sha256(source.CACHED) == report["sha256"]
    with np.load(source.CACHED) as z:
        equal(z["ids"], ids)
        equal(z["groups"], g)
        orders, inv = np.unique(g, return_inverse=True)
        equal(z["fold"], (np.random.default_rng(source.pt.SEED).permutation(len(orders)) % 4)[inv])
        return z["ratios"]


def designs(x, g, ids, source=fs):
    pay, _, arrays = lin.design(x, g, ids)
    _, _, _, _, Z, V = arrays
    rows, pooled = cv.up.pooled_states.design(x, g)
    rates2 = rates(g, ids, source)[:, rows]
    equal(pooled[-1], rates2[0])
    banks = list(dp.layouts(x, g, rows))
    where = np.searchsorted(rows, pay)
    equal(rows[where], pay)
    gates = []
    bills = []
    for j, ratio in enumerate(rates2):
        variant = (*pooled[:-1], ratio)
        cfg = dp.calibrate(banks, variant)
        prior = np.zeros(len(rows))
        for (i, *_), spec in zip(banks, cfg, strict=True):
            prior[i] = expit(variant[-2][i] + spec["bias"] + spec["scale"] * ratio[i])
        equal(np.flatnonzero(prior), where)
        context = dp.context(banks, len(rows), cfg)
        _, post = dp.partition(context, 1 - prior, prior)
        a, b = [logit(p[where].clip(1e-6, 1 - 1e-6)) for p in (prior, post)]
        gate = np.c_[Z[:, :-2], 0.3 * a, 0.3 * (b - a)]
        if j == 0:
            np.testing.assert_allclose(expit(b), expit(V), rtol=0, atol=1e-10)
            np.testing.assert_allclose(gate, Z, rtol=0, atol=1e-9)
        gates.append((rows, variant))
        bills.append((*arrays[:-2], gate, b))
    moved = abs(expit(bills[1][-1]) - expit(V))
    return (
        pay,
        gates,
        bills[1],
        dict(payers=len(pay), mean_abs=float(moved.mean()), over_01=int((moved > 0.1).sum())),
    )


def update_bill(x, y, g, f, pay, arrays):
    data, bank, rows, service = pc.inputs(x, g)
    equal(bank, pay)
    rows = rows[rows < len(y)]
    partial = pc.partial_design(x, g, data, pay, rows, service)
    full = np.flatnonzero(pay < len(y))
    pred = np.full(len(y), np.nan)
    blank = np.empty(0, int)
    for k in np.unique(f):
        t = full[f[pay[full]] != k]
        held = full[f[pay[full]] == k]
        ask = f[rows] == k
        assert not np.intersect1d(g[pay[t]], g[: len(y)][f == k]).size
        params = lin.coefficients(t, blank, arrays, y[pay[t]], blank, "separate")
        known, extra = pc.predict(params, arrays, held, partial, ask, np.full(len(rows), np.nan))
        pred[pay[held]] = known
        pred[rows[ask]] = extra[0]
    assert np.isfinite(pred).sum() == 3568
    return pred


def panel(x, y, g, ids, pay, gates, new_bill, count):
    n = len(y)
    folder = cv.OUT if count == 6 else tw.OUT
    f = tw.folds(g, n) % count
    report = json.loads((cv.REPORT / ("sixfold.json" if count == 6 else "twelvefold.json")).read_text())
    path = folder / "replay.npz"
    assert cv.b.sha256(path) == report["sha256"]
    with np.load(path) as z:
        equal(z["ids"], ids[:n])
        equal(z["fold"], f)
        oldst = {k: z[k] for k in ("ranked", "food_density")}
        raw = z["bases"][1] if count == 6 else z["bases"]
        oldprice = z["price"][1] if count == 6 else z["price"]
        if count == 6:
            shift, bill = ss.extras(x, y, g, ids, f)
        else:
            shift, bill = z["shift"], z["bill_estimate"]
    aligned = np.full(n, np.nan)
    for k in range(count):
        with np.load(folder / f"{k}_aligned.npz") as z:
            t, q = np.flatnonzero(f != k), np.flatnonzero(f == k)
            for key, val in dict(t=t, q=q, ids=ids[q], labels=y[t], weights=cv.b.WEIGHT).items():
                equal(z[key], val)
            aligned[q] = z["p"]
    ref, price = [cv.price_signal(y, g, f, aligned, a) for a in gates]
    np.testing.assert_allclose(ref, oldprice, rtol=0, atol=1e-10)
    before = ss.assemble(oldst, raw, ref, shift, bill)[-1]
    with np.load(tw.OUT / "replay.npz") as z:
        target = z["previous"][-1] if count == 6 else z["combined"]
        np.testing.assert_allclose(before, target, rtol=0, atol=1e-10)
        equal(before >= 0.5, target >= 0.5)
    updated = update_bill(x, y, g, f, pay, new_bill)
    equal(np.isfinite(updated), np.isfinite(bill))
    after = np.stack(
        [
            ss.assemble(oldst, raw, a, shift, b)[-1]
            for a, b in ((price, updated), (price, bill), (ref, updated))
        ]
    )
    np.testing.assert_allclose(after[0] - before, after[1] + after[2] - 2 * before, atol=1e-14, rtol=0)
    print(count, ((before >= 0.5) == y).sum(), ((after >= 0.5) == y).sum(1), flush=True)
    return before, after


def run(source=fs):
    x, y, g, ids = cv.b.load_manifest()
    pay, gates, alt, aux = designs(x, g, ids, source)
    pairs = [panel(x, y, g, ids, pay, gates, alt, count) for count in (6, 12)]
    stats, ok = cv.up.sleep_propensity.assess(y, g, pairs, METHODS)
    right = np.stack([(p >= 0.5) == y for p, _ in pairs])
    for j, key in enumerate(METHODS):
        hit = np.stack([(a[j] >= 0.5) == y for _, a in pairs])
        stats[key].update(
            correct=hit.sum(1).tolist(),
            net_by_size=(hit.sum(1) - right.sum(1)).tolist(),
            fixed_shared_error=hit[:, ~right.any(0)].sum(1).tolist(),
            lost_shared_correct=(~hit[:, right.all(0)]).sum(1).tolist(),
        )
    main = stats[METHODS[0]]
    passed = ok and min(main["net_by_size"]) > 0 and min(main["by_split_log_gain"]) > 0
    result = dict(
        protocol=source.PROTOCOL,
        panels=[6, 12],
        reference=right.sum(1).tolist(),
        aux=aux,
        order=["mean", "lower", "upper"],
        stats=stats,
        advance=bool(passed),
        limits="Each order is withheld from supervised estimators of both arms. Price evidence uses only visible charges, registration fields and aggregate tariffs. The same development orders inform both scores.",
    )
    filename = {fs: "fare_transfer.json", age_offsets: "age_transfer.json"}.get(
        source, source.__name__.rsplit(".", 1)[-1] + "_transfer.json"
    )
    print(result["reference"], main["correct"], main["log_gain"], passed)
    (cv.REPORT / filename).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--age-offsets", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(1):
        run(age_offsets if args.age_offsets else fs)
