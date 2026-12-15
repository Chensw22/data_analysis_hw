"""Replay the price promotion on held bookings without changing the final bill estimator."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import four_choice as fc
from experiments.local_d15 import fare_transfer as ft, grid_prices as grid, proper_scores as ps
from experiments.local_d15.fare_transfer import cv, equal
from experiments.local_d15.support_scale import rn

PROTOCOL = "890e9e71"
NAMES = ("replace", "new_only", "cancel_only", "retained")


def offsets(args, f, key, pairs):
    x, y, g, ids = args
    shift = np.full(len(y), np.nan)
    name = "new" if key == "sixfold" else key
    for k, (t, q, teacher) in enumerate(rn.signed_tariff.teachers(name, x, y, g, ids, f)):
        equal(t, np.flatnonzero(f != k))
        equal(q, np.flatnonzero(f == k))
        assert not np.intersect1d(g[t], g[q]).size
        shift[q] = rn.offsets(pairs, t, q, y[t], teacher)[0][0]
    assert np.isfinite(shift).all()
    return shift


def raw_stage(args, key, f, cell, digest, pairs):
    x, y, g, ids = args
    reg = np.full(len(y), np.nan)
    if key in cv.up.PANELS:
        tag, raw, stages, refs = cv.up.extra.source(key, *args)
        equal(f, tag)
        food, ranked = stages[-1], refs["ranked"]
        for k in np.unique(f):
            spec = cv.up.ar.specs(key, int(k), y, g, ids, cell, digest)
            equal(spec["q"], np.flatnonzero((f == k) & (cell[: len(y)] < 4)))
            equal(spec["t"], np.flatnonzero((f != k) & (cell[: len(y)] < 4)))
            with np.load(cv.up.ar.OUT / f"{key}{k}.npz") as z:
                for name, v in spec.items():
                    equal(z[name], v)
                reg[spec["q"]] = z["scores"][1]
        shift = offsets(args, f, key, pairs)
        archived = None
    else:
        folder = {"sixfold": cv.OUT, "twelvefold": ft.tw.OUT, "fresh": ps.fa.fresh.OUT}[key]
        with np.load(folder / "replay.npz") as z:
            equal(z["fold"], f)
            equal(z["ids"], ids[: len(y)])
            food, ranked = z["food_density"], z["ranked"]
            raw = z["bases"][1] if key == "sixfold" else z["bases"]
            archived = z["price"][1] if key == "sixfold" else z["price"]
            shift = offsets(args, f, key, pairs) if key == "sixfold" else z["shift"]
            if key == "fresh":
                reg = z["aligned"]
        if key != "fresh":
            for k in np.unique(f):
                with np.load(folder / f"{k}_aligned.npz") as z:
                    t, q = np.flatnonzero(f != k), np.flatnonzero(f == k)
                    for name, v in dict(t=t, q=q, ids=ids[q], labels=y[t], weights=cv.b.WEIGHT).items():
                        equal(z[name], v)
                    reg[q] = z["p"]
    adjusted = np.where(shift == 0, food, expit(logit(food) + shift))
    return dict(food_density=adjusted, ranked=ranked), raw, reg, archived


def panel(args, refs, components, f, pay, options, gates):
    x, y, g, _ = args
    stages, raw, reg, archived = components
    old, new = [cv.price_signal(y, g, f, reg, a) for a in gates]
    if archived is not None:
        np.testing.assert_allclose(old, archived, atol=1e-10, rtol=0)
    original, alt = [cv.upgrade(stages, raw, a) for a in (old, new)]
    bill = ft.update_bill(x, y, g, f, pay, options)
    active = np.zeros(len(y), bool)
    active[pay[pay < len(y)]] = True
    np.testing.assert_allclose(
        0.75 * original[active] + 0.25 * bill[active], refs[active], atol=1e-10, rtol=0
    )
    use = (
        np.isfinite(np.stack([old, new]))
        & active
        & (np.maximum.reduce([raw[0], raw[1], *stages.values()]) < 0.5)
    )
    a, b = use
    diff = np.where(active, 0.75 * (alt - original), 0)
    idx = np.stack([a | b, b & ~a, a & ~b, a & b])
    out = refs + idx * diff
    np.testing.assert_allclose(0.75 * alt[active] + 0.25 * bill[active], out[0, active], atol=1e-10, rtol=0)
    np.testing.assert_allclose((out[1:] - refs).sum(0), out[0] - refs, atol=1e-13, rtol=0)
    assert ((out > 0) & (out < 1)).all()
    return out, idx.sum(1).tolist()


def formal(args, gates, pay):
    x, y, g, ids = args
    n = len(y)
    predict, reg, valid, _ = fc.m.u.setup(*args)
    equal(pay, np.flatnonzero(valid))
    prior = json.loads((fc.REPORT / "four_boundary.json").read_text())
    i, p, use, out, scores, _ = fc.test_case(*args, predict, reg, valid, prior)
    names, best = fc.scored()
    equal(names, ids[n:])
    equal(best[i - n] >= 0.5, out[fc.ARM] >= 0.5)
    table = []
    for rows, model in gates:
        t = np.flatnonzero(rows < n)
        q = np.searchsorted(rows, i)
        equal(rows[q], i)
        assert not np.intersect1d(g[rows[t]], g[i]).size
        table.append(cv.up.pooled_states.fit(model, t, q, y[rows[t]], "joint")[0])
    np.testing.assert_allclose(table[0], scores[-1], rtol=0, atol=1e-10)
    potential = (np.min(scores[:-1], axis=0) >= 0.6) & (p[i - n] < 0.5)
    _, data = cv.up.source("test", *args)
    (_, root), raw, paid, _ = fc.m.labels(data, i, n)
    candidate = potential & (np.maximum.reduce([root, *raw[:2], paid]) < 0.5)
    earlier, later = [candidate & (s >= 0.6) for s in table]
    equal(earlier, use[fc.ARM])
    assert earlier.sum() == 10
    return dict(
        rows=len(i),
        threshold_crosses=int(((table[0] >= 0.6) != (table[1] >= 0.6)).sum()),
        other_requirements=int(candidate.sum()),
        added=int((later & ~earlier).sum()),
        removed=int((earlier & ~later).sum()),
        kept=int((earlier & later).sum()),
    )


def run():
    args, panels, folds, current, _, _, sources = ps.references()
    x, y, g, ids = args
    pay, gates, _, _ = ft.designs(x, g, ids, grid)
    known, _, design = ps.lin.design(x, g, ids)
    equal(known, pay)
    route = ps.rw.variants(x, g, pay, design)[0][1]
    cell = cv.at.profiles(x, g)[0]
    digest = cv.up.ar.tables(x, g)[1]
    fixed, _ = rn.recover(x, ids)
    pairs = list(
        zip(
            *(rn.material(frame, g, cell, x.Deck.notna().to_numpy(bool)) for frame in (x, fixed)), strict=True
        )
    )
    parts = []
    counts = {}
    for key, f, r in zip(panels, folds, current, strict=True):
        comp = raw_stage(args, key, f, cell, digest, pairs)
        out, counts[key] = panel(args, r, comp, f, pay, route, gates)
        print(key, counts[key], ps.po.paired(y, slice(None), r, out[0]), flush=True)
        parts.append((r, out))
    report = ps.evaluate(args, folds, panels, parts, NAMES)
    rest = [a for k, a in zip(panels, parts, strict=True) if k not in ("sixfold", "twelvefold")]
    assert len(rest) == 7
    checks = {}
    passed = True
    for label, v in [("orders", g), ("blocks", (g - 1) // 128)]:
        checks[label], ok = cv.up.sleep_propensity.assess(y, v[: len(y)], rest, NAMES)
        passed &= ok
    moves = np.stack([((out[0] >= 0.5) == y).astype(int) - ((r >= 0.5) == y) for r, out in parts])
    net = moves.sum(0)
    repeat = dict(
        people=int(np.any(moves, axis=0).sum()),
        by_count=np.bincount(abs(moves).sum(0), minlength=10)[1:].tolist(),
        only_corrected=int((net > 0).sum()),
        only_harmed=int((net < 0).sum()),
    )
    assert (abs(moves).sum(0) == abs(net)).all()
    main = report["primary"]
    robust = all(v["net"] >= 0 and v["log_gain"] >= 0 for v in main.values()) and all(
        main[k]["net"] > 0 and main[k]["log_gain"] > 0 for k in panels if k not in ("sixfold", "twelvefold")
    )
    live = formal(args, gates, pay)
    passed = passed and robust and report["common"] and live["added"] > 0
    report.update(
        protocol=PROTOCOL,
        inputs=sources,
        parent=grid.PROTOCOL,
        counts=counts,
        seven=checks,
        repeat=repeat,
        official=live,
        advance=bool(passed),
        limits="The gate-only control was chosen on sixths and twelfths. Seven further splits reuse the same outcomes. No upload.",
    )
    print(checks["orders"]["replace"], repeat, live, passed, flush=True)
    (cv.REPORT / "grid_gate.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
