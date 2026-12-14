"""Replay the six/twelve-fold estimator on all test orders. The incumbent never enters a fit."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import aligned_eval, booking3_eval, four_choice
from experiments.local_d15 import support_scale as ss, stage_calibration as sc
from experiments.local_d15.support_scale import cv, lin, pc, rn, tw

PROTOCOL = "71184157"
CACHE = tw.OUT.parent / PROTOCOL / "full.npz"
STAGES = (*cv.replay.CHECKPOINTS, *ss.cn.NAMES)
CUTS = [0.1, 0.3, 0.4, 0.5, 0.6, 0.7, 0.9]
NAMES = ("earth_f", "earth_other", "mars_paid", "other_paid", "earth_unpaid", "other_unpaid")


def full_prices(x, y, g, ids, cell):
    n = len(y)
    t, q = np.arange(n), np.arange(n, len(ids))
    assert not np.intersect1d(g[t], g[q]).size and "Transported" not in x
    _, _, pair, region, earth = aligned_eval.predictions(x, ids, y, g, cell)
    raw = [pair["pair"][q], region[q], np.where(cell[q] < 2, earth[q], np.nan)]
    stages = cv.replay.predict(x, g, ids, t, y, q, raw)
    deviation = {}
    for k in cv.replay.CHECKPOINTS[3:]:
        with np.load(cv.up.CACHE / (k + ".npz")) as z:
            cv.equal(ids, z["ids"])
            expected = z["aligned"][q]
        deviation[k] = float(np.max(abs(stages[k] - expected)))
        np.testing.assert_allclose(stages[k], expected, atol=1e-10, rtol=0)
        cv.equal(stages[k] >= 0.5, expected >= 0.5)
    _, digest, _ = cv.up.ar.tables(x, g)
    with np.load(cv.up.ar.OUT / "test.npz") as z:
        for key, value in dict(ids=ids, labels=y, checkpoint=cv.b.WEIGHT, seed=441, digest=digest).items():
            cv.equal(z[key], value)
        aligned = z["scores"][1]
    rows, arrays = cv.up.pooled_states.design(x, g)
    tr, held = np.flatnonzero(rows < n), np.flatnonzero(rows >= n)
    pooled = np.full(len(q), np.nan)
    pooled[rows[held] - n] = cv.up.pooled_states.fit(arrays, tr, held, y[rows[tr]], "joint")[0]
    price = np.where(np.minimum(aligned, pooled) >= 0.60, (aligned + pooled) / 2, np.nan)
    original = cv.upgrade(stages, raw, price)
    saved = json.loads((cv.up.REPORT / "upward_local.json").read_text())
    file = cv.up.CACHE / saved["cache"]
    assert cv.b.sha256(file) == saved["sha256"]
    with np.load(file) as z:
        cv.equal(z["ids"], ids)
        cv.equal(z["group"], g)
        for tag in cv.up.PANELS:
            np.testing.assert_allclose(original, z[tag][q], atol=1e-10, rtol=0)
            cv.equal(original >= 0.5, z[tag][q] >= 0.5)
        deviation["prices"] = float(np.max(abs(original - z["aligned"][q])))
    return stages, raw, price, deviation


def corrections(x, y, g, ids, cell):
    n = len(y)
    t, q = np.arange(n), np.arange(n, len(ids))
    registered = x.Deck.notna().to_numpy(bool)
    fixed, _ = rn.recover(x, ids)
    pairs = list(zip(*(rn.material(frame, g, cell, registered) for frame in (x, fixed)), strict=True))
    design = np.c_[
        booking3_eval.inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)
    ]
    teacher = booking3_eval.inner_teacher(design, g, y, t)
    shift = rn.offsets(pairs, t, q, y, teacher)[0][0]
    assert not shift[~registered[q]].any()
    data, pay, rows, service = pc.inputs(x, g)
    check, _, arrays = lin.design(x, g, ids)
    cv.equal(pay, check)
    tr, held = np.flatnonzero(pay < n), np.flatnonzero(pay >= n)
    ask = rows >= n
    partial = pc.partial_design(x, g, data, pay, rows, service)
    for _, _, w, _, _ in partial[-1]:
        np.testing.assert_allclose(w[0].sum(1), 1, atol=1e-10, rtol=0)
    blank = np.empty(0, int)
    params = lin.coefficients(tr, blank, arrays, y[pay[tr]], blank, "separate")
    known, extra = pc.predict(params, arrays, held, partial, ask, np.full(len(rows), np.nan))
    bills = np.full(len(q), np.nan)
    bills[pay[held] - n] = known
    bills[rows[ask] - n] = extra[0]
    assert (len(tr), len(held), ask.sum(), np.isfinite(bills).sum()) == (3200, 1598, 190, 1788)
    return shift, bills


def predict(x, y, g, ids):
    n = len(y)
    cell = cv.at.profiles(x, g)[0]
    stages, raw, price, errors = full_prices(x, y, g, ids, cell)
    print("Replay", errors, flush=True)
    shift, bills = corrections(x, y, g, ids, cell)
    steps = ss.assemble(stages, raw, price, shift, bills)
    stages.update(zip(ss.cn.NAMES, steps, strict=True))
    assert tuple(stages) == STAGES
    result = dict(
        ids=ids[n:],
        groups=g[n:],
        cell=cell[n:],
        price=price,
        shift=shift,
        bill_estimate=bills,
        bases=np.stack(raw),
        **stages,
    )
    CACHE.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE, **result)
    with np.load(CACHE) as z:
        for key, value in result.items():
            cv.equal(z[key], value)
    return stages, cell, errors


def mix_effect(y, groups, cell, held, query, repeat=3000):
    n = len(y)
    assert len(cell) == n + len(query)
    _, a = np.unique(groups[:n], return_inverse=True)
    _, b = np.unique(groups[n:], return_inverse=True)
    size = 1 + len(CUTS)
    code = cell * size + np.digitize(np.r_[held, query], CUTS)
    right = (held >= 0.5) == y

    def compare(w, t):
        def tally(idx, weights):
            return np.bincount(idx, weights=weights, minlength=len(NAMES) * size).reshape(len(NAMES), size)

        sup = tally(code[:n], w)
        hit = tally(code[:n], w * right)
        out = tally(code[n:], t)
        mean = hit.sum(1) / sup.sum(1)
        acc = np.divide(hit, sup, out=np.broadcast_to(mean[:, None], sup.shape).copy(), where=sup > 0)
        raw = hit.sum() / sup.sum()
        return np.array([mean @ out.sum(1) / out.sum() - raw, (acc * out).sum() / out.sum() - raw]), int(
            out[sup == 0].sum()
        )

    changes, empty = compare(np.ones(n), np.ones(len(query)))
    rng = np.random.default_rng(20270218)

    def draw(inv):
        m = inv.max() + 1
        return np.bincount(rng.integers(m, size=m), minlength=m)[inv]

    draws = np.stack([compare(draw(a), draw(b))[0] for _ in range(repeat)])
    values = 100 * np.vstack([changes, np.quantile(draws, [0.025, 0.975], axis=0)]).T
    return dict(
        correct=int(right.sum()),
        accuracy_pct=round(100 * float(right.mean()), 6),
        groups_only_pp=values[0].round(6).tolist(),
        groups_and_bins_pp=values[1].round(6).tolist(),
        test_fallback=empty,
    )


def profile(p, cell, y=None):
    def measure(i):
        z = p[i]
        entry = dict(
            n=len(z),
            positive=int((z >= 0.5).sum()),
            uncertain=int((abs(z - 0.5) < 0.1).sum()),
            confidence=round(float(np.maximum(z, 1 - z).mean()), 6),
        )
        if y is not None:
            entry["correct"] = int(((z >= 0.5) == y[i]).sum())
        return entry

    return {"all": measure(np.arange(len(p))), **{k: measure(cell == j) for j, k in enumerate(NAMES)}}


def audit(x, y, g, ids, stages, cell, errors):
    n = len(y)
    fold, panels, _, _ = sc.inputs(y, g, ids)
    assert set(fold) == set(range(12))
    pred = stages["combined"]
    result = {}
    for size, held in zip((6, 12), panels[1:], strict=True):
        result[str(size)] = dict(mix=mix_effect(y, g, cell, held, pred), profile=profile(held, cell[:n], y))
    print("Composition", [v["mix"] for v in result.values()])
    # The reference is an output comparison only. It is never used to target a specific score.
    names, incumbent = four_choice.scored()
    cv.equal(names, ids[n:])
    chosen = incumbent >= 0.5
    rows = {}
    for name, prob in stages.items():
        new = prob >= 0.5
        mask = new != chosen
        rows[name] = dict(
            positive=int(new.sum()),
            different=int(mask.sum()),
            up=int((mask & new).sum()),
            down=int((mask & chosen).sum()),
            by_group=np.bincount(cell[n:][mask], minlength=6).tolist(),
            margin_over_20=int((mask & (abs(prob - 0.5) >= 0.20)).sum()),
        )
    print("Changes from incumbent", rows["combined"])
    w = stages["prices"] >= 0.5
    moved = (pred >= 0.5) != w
    info = dict(
        changed=int(moved.sum()),
        now_agree=int((moved & (w != chosen)).sum()),
        now_disagree=int((moved & (w == chosen)).sum()),
    )
    assert (
        rows["combined"]["different"]
        == rows["prices"]["different"] + info["now_disagree"] - info["now_agree"]
    )
    return dict(
        protocol=PROTOCOL,
        sha256=cv.b.sha256(CACHE),
        cache=str(CACHE.relative_to(cv.b.ROOT)),
        base_max_error=errors,
        groups=NAMES,
        order=["estimate", "lower", "upper"],
        bin_cuts=CUTS,
        bootstrap_orders=3000,
        test=profile(pred, cell[n:]),
        development=result,
        reference="59879182",
        compared_to_reference=rows,
        prices_to_combined=info,
        limits="Reused development orders. Standardization describes mix effects at fixed predictions, not test accuracy. Only the aggregate comparison uses the incumbent. No public scores or test outcomes entered fitting.",
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        args = cv.b.load_manifest()
        parts = predict(*args)
        report = audit(*args, *parts)
        (cv.REPORT / "full_roster.json").write_text(json.dumps(report, indent=2) + "\n")
