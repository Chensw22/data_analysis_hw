"""Replay the fixed confidence rule on the legacy five folds before transferring a change."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import firm_bill as fb

fs, ps, cv, tr = fb.fs, fb.ps, fb.cv, fb.tr
jd, rb = fs.rf.jd, fs.rb
PROTOCOL = "d82c4dc3"


def stats(y, g, f, old, new, z, backup):
    n = len(y)
    score = ps.po.paired(y, slice(None), old[:n], new[:n])
    a = old >= 0.5
    b = new >= 0.5
    switch = a != b
    flag = b[:n]
    use = switch[:n] & ~z["blocked"]
    scores = {}
    eligible = True
    gains = []
    for name, proxy in zip(("plain", "restored"), z["views"], strict=True):
        gain, row = jd.paired(f, y, proxy[:n], flag, use)
        compare = np.where(use, flag, proxy[:n])
        cv.equal(gain, ((compare == y).astype(int) - (proxy[:n] == y)))
        gains.append(gain)
        scores[name] = row
        eligible &= min(row["by_fold"]) >= 0
    worst = np.minimum(*gains)
    for key, group in (("orders", g[:n]), ("blocks", (g[:n] - 1) // 128)):
        scores[key] = jd.interval(group, worst)
        eligible &= scores[key][1] > 0
    direct = [ps.po.paired(y, f == k, old[:n], new[:n]) for k in range(5)]
    for key in ("fixed", "harmed", "net"):
        cv.equal(score[key], sum(v[key] for v in direct))
    sel = switch[n:] & ~z["locked"]
    formal = {}
    for key, anchor in (("best", z["best"]), ("backup", backup)):
        pred = np.where(sel, b[n:], anchor)
        cv.equal(pred[z["locked"]], anchor[z["locked"]])
        flip = anchor != pred
        formal[key] = dict(
            up=int((flip & pred).sum()),
            down=int((flip & ~pred).sum()),
            reserved=int((flip & z["reserved"]).sum()),
            overlap=int((flip & (backup != z["best"])).sum()),
            against_legacy=((z["views"][:, n:] != pred) & flip).sum(1).tolist(),
            distance_to_best=int((pred != z["best"]).sum()),
        )
    return dict(
        direct=score,
        folds=direct,
        blocked=int((switch[:n] & z["blocked"]).sum()),
        protected=int((switch[n:] & z["locked"]).sum()),
        legacy=scores,
        supported=bool(eligible),
        formal=formal,
    )


def run():
    args, cell, _, _, _, sources, z = fs.references()
    x, y, g, ids = args
    n = len(y)
    f = z["fold"]
    before, _, after, _ = fs.rf.updated(z["base"], z["full"], z["rows"], cell)
    base = after[1]
    source = rb.report("regional_floor")
    assert source["protocol"] == fs.rf.PROTOCOL
    h = source["metrics"]["integrated"]["history"]
    assert ps.po.paired(y, slice(None), before[1, :n], base[:n]) == {
        k: v for k, v in h.items() if k != "by_fold"
    }
    packet = rb.report("location_veto")["packet"]
    path = rb.ev.ROOT / packet["file"]
    assert rb.me.sha(path) == packet["sha256"]
    saved = pd.read_csv(path)
    cv.equal(ids[n:], saved.PassengerId)
    backup = saved.Transported.to_numpy(bool)
    cv.equal((backup != z["best"]).sum(), 74)
    sources["backup"] = packet["sha256"]
    for k in range(5):
        assert not np.intersect1d(g[:n][f == k], g[:n][f != k]).size
    pay = ps.lin.design(x, g, ids)[0]
    rows = z["rows"]
    tags = np.r_[f, np.full(len(g) - n, 5)][rows]
    pred = fb.panel(base, rows, tags, z["full"][1], cell, np.isin(rows, pay))[0]
    for k in range(6):
        sel = np.flatnonzero(tags == k)[::-1]
        i = rows[sel]
        other = fb.panel(
            base[i], np.arange(len(i)), tags[sel], z["full"][1][:, sel], cell[i], np.isin(i, pay)
        )[0]
        np.testing.assert_allclose(pred[:, i], other, rtol=0, atol=1e-10)
        cv.equal(pred[:, i] >= 0.5, other >= 0.5)
    check = rb.report("firm_bill")
    assert check["protocol"] == fb.PROTOCOL
    assert tr.formal(base[n:], pred[:, n:], z) == check["formal"]
    scores = {}
    for key, v in zip(fb.NAMES, pred, strict=True):
        row = stats(y, g, f, base, v, z, backup)
        scores[key] = row
        print(key, row["direct"]["net"], row["legacy"]["orders"], row["formal"]["backup"], flush=True)
    for label in ("plain", "restored"):
        for k in ("net", "fixed", "harmed"):
            cv.equal(
                scores["confident"]["legacy"][label][k],
                sum(scores[s]["legacy"][label][k] for s in ("up", "down")),
            )
    result = dict(
        protocol=PROTOCOL,
        sources=sources,
        methods=scores,
        development=check["advance"],
        advance=check["advance"] and scores["confident"]["supported"],
        limits="Uses the original held-out five-fold forecasts and no query outcomes in calibration. Both legacy starting votes are approximations. Same training labels across development and legacy; test is unscored.",
    )
    (cv.REPORT / "bill_history.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
