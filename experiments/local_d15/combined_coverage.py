"""Count changes to test predictions already covered by the best archived submission."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import four_choice
from experiments.local_d15 import partial_charge as pc, restored_neighbors as rn
from experiments.local_d15.linear_location import cv

NAMES = ("bills", "neighbors", "combined")


def reference(x, y, g, ids):
    n = len(y)
    _, (_, _, raw, ranked, food) = cv.up.source("test", x, y, g, ids)
    with np.load(cv.up.ar.OUT / "test.npz") as z:
        cv.equal(z["ids"], ids)
        cv.equal(z["labels"], y)
        cv.equal(z["digest"], cv.up.ar.tables(x, g)[1])
        aligned = z["scores"][1]
    rows, arrays = cv.up.pooled_states.design(x, g)
    t, q = np.flatnonzero(rows < n), np.flatnonzero(rows >= n)
    pooled = np.full(len(x) - n, np.nan)
    pooled[rows[q] - n] = cv.up.pooled_states.fit(arrays, t, q, y[rows[t]], "joint")[0]
    price = np.where(np.minimum(aligned, pooled) >= 0.6, (aligned + pooled) / 2, np.nan)

    def adjust(delta):
        after = np.where(delta == 0, food, expit(logit(food) + delta))
        return cv.upgrade(dict(ranked=ranked, food_density=after), raw, price)

    p = adjust(0.0)
    with np.load(cv.up.CACHE / "upward_prices.npz") as z:
        cv.equal(z["ids"], ids)
        np.testing.assert_allclose(z["aligned"][n:], p, rtol=0, atol=1e-10)
        cv.equal(z["aligned"][n:] >= 0.5, p >= 0.5)
    return p, adjust


def runner(x, y, g, ids, p, adjust):
    data, bank, rows, service = pc.inputs(x, g)
    pay, _, arrays = pc.lin.design(x, g, ids)
    cv.equal(bank, pay)
    n = len(y)
    rows = rows[rows >= n]
    design = pc.partial_design(x, g, data, pay, rows, service)
    assert all(np.all(w[0].sum(1) > 0) for _, _, w, _, _ in design[-1])
    held = np.flatnonzero(pay >= n)
    j = np.r_[pay[held], rows] - n
    assert len(held) == 1598 and len(rows) == 190 and len(np.unique(j)) == len(j)
    cell = cv.at.profiles(x, g)[0]
    reg = x.Deck.notna().to_numpy()
    fixed, _ = rn.recover(x, ids)
    old, new = (rn.material(z, g, cell, reg) for z in (x, fixed))
    pairs = list(zip(old, new, strict=True))
    blank = np.array([], int)
    query = np.arange(n, len(g))
    assert not np.intersect1d(g[:n], g[n:]).size

    def predict(t, teacher):
        shift = rn.offsets(pairs, t, query, y[t], teacher)[0][0]
        neighbors = adjust(shift)
        train = np.flatnonzero(np.isin(pay, t))
        params = pc.lin.coefficients(train, blank, arrays, y[pay[train]], blank, "separate")
        complete, extra = pc.predict(params, arrays, held, design, np.ones(len(rows), bool), p[rows - n])
        bill = np.r_[complete, extra[0]]
        out = np.stack([p, neighbors, neighbors])
        out[0, j] = 0.75 * p[j] + 0.25 * bill
        out[2, j] = 0.75 * neighbors[j] + 0.25 * bill
        assert ((out > 0) & (out < 1)).all()
        return out >= 0.5

    return predict


def run():
    x, y, g, ids, base = cv.at.inputs()
    n = len(y)
    names, best = four_choice.scored()
    cv.equal(names, ids[n:])
    p, adjust = reference(x, y, g, ids)
    predict = runner(x, y, g, ids, p, adjust)
    t, q, teacher = next(rn.signed_tariff.teachers("full", x, y, g, ids, None))
    cv.equal(t, np.arange(n))
    cv.equal(q, np.arange(n, len(g)))
    forecast = predict(t, teacher)
    repeat = []
    for panel, f, _ in rn.panels(y, g, ids, base):
        key = "new" if panel == "sixfold" else panel
        for k, (t, _, teacher) in enumerate(rn.signed_tariff.teachers(key, x, y, g, ids, f)):
            cv.equal(t, np.flatnonzero(f != k))
            repeat.append(predict(t, teacher))
        print(panel, len(repeat), flush=True)
    assert len(repeat) == 26
    support = (np.stack(repeat) == forecast).sum(0)
    original = p >= 0.5
    benchmark = best >= 0.5
    prior = original != benchmark
    metrics = {}
    new = []
    for method, label, count in zip(NAMES, forecast, support, strict=True):
        change = label != original
        extra = change & ~prior
        new.append(extra)
        metrics[method] = dict(
            changed=int(change.sum()),
            already_best=int((change & prior).sum()),
            additional=int(extra.sum()),
            up=int((extra & label).sum()),
            down=int((extra & ~label).sum()),
            support=np.sort(count[extra]).tolist(),
            different_from_best=int((label != benchmark).sum()),
        )
    check = json.loads((cv.REPORT / "bill_transfer.json").read_text())["test"]
    for field, key in (("changed", "local"), ("already_best", "already_best")):
        assert metrics["bills"][field] == sum(a[key] for a in check.values())
    report = dict(
        protocol="37465555",
        test=len(names),
        anchor=59879182,
        initial_disagreement=int(prior.sum()),
        refits=len(repeat),
        metrics=metrics,
        added_by_neighbors=int((new[2] & ~new[0]).sum()),
        removed_by_neighbors=int((new[0] & ~new[2]).sum()),
        limits="Fixed test base and price gate. Only two changes were refit. Agreement on predictions is not a measure of accuracy. No test outcomes or leaderboard deltas used.",
    )
    print(report, flush=True)
    (cv.REPORT / "combined_coverage.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
