"""Evaluate the independent lift of upward changes on the same recovered Earth orders."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import extended_vote as ev
from experiments.local_d15.extended_vote import equal, md, me, kv

PROTOCOL = "67c0278c"
OUT = me.OUT.parent / PROTOCOL


def compare(g, age, truth, fold, eligible, pred, scope, proxy, actual):
    select = eligible & ~pred
    other = eligible & pred
    zero = np.zeros_like(pred)
    flags = [
        scope & ~proxy & ~actual,
        scope & ~proxy & actual,
        scope & proxy & ~actual,
        scope & proxy & actual,
    ]
    equal(np.sum(flags, axis=0), scope)
    cols = [select & truth, select & ~truth, other, other & ~truth, zero, zero]
    delta = np.where(truth, 1, -1) * select
    equal((pred | select).astype(int) - pred, select)
    equal(int(((pred | select) == truth).sum()) - int((pred == truth).sum()), int(delta.sum()))
    by_fold = np.bincount(fold[select], weights=delta[select], minlength=5).astype(int)
    rng = np.random.default_rng(md.SEED)
    n = len(pred)
    a = md.totals(g[:n], age[:n], cols, rng)
    b = md.totals(g[n:], age[n:], flags, rng)
    pooled = md.stress(a.sum(1, keepdims=True), b.sum(1, keepdims=True))
    split = md.stress(a, b)
    equal(by_fold.sum(), pooled["proxy"][0])
    return dict(
        train=a[0].tolist(),
        test=b[0].tolist(),
        fixed=int(cols[0].sum()),
        harmed=int(cols[1].sum()),
        fold=by_fold.tolist(),
        net=int(delta.sum()),
        changed=int(flags[0].sum()),
        orders=len(np.unique(g[n:][flags[0]])),
        pooled=pooled,
        stratified=split,
    ), flags[0]


def check(args, cell, early):
    x, y, g, ids = args
    n = len(y)
    j, f, added, down, ref, _, new = ev.held(args, cell, early)
    ranked = np.zeros(n, bool)
    folds = np.full(n, -1)
    for k in range(5):
        with np.load(ev.OUT / f"stage{k}.npz") as z:
            assert np.isfinite(z["ranked"]).all()
            ranked[z["u"]] = z["ranked"] >= 0.5
            folds[z["u"]] = k
    equal(folds[j], f)
    equal(ranked[j] & ~new, down)
    order, actual, proxy, protected, active, base, final = ev.test_reference(args, cell, early)
    equal(order, ids[n:])
    age = x.Age.to_numpy(float)
    pred = np.zeros(n, dtype=bool)
    pred[j] = ref
    can = np.zeros(n, dtype=bool)
    can[j] = new
    scope = active & final & ~protected
    old = (~added) & (~ref) & new
    if not early:
        previous = json.loads((me.REPORT / "receipt_votes.json").read_text())["results"]["both"]["combined"]
        equal(int((2 * y[j[old]] - 1).sum()), previous["net"][1])
    parent = json.loads((me.REPORT / ("extended_early.json" if early else "extended_full.json")).read_text())
    equal((ref == y[j]).sum(), parent["details"]["total"]["before"])
    downmove = active & base & ~final & ~protected & proxy & actual
    equal(downmove.sum(), np.sum(parent["test"], axis=0)[0])
    res = {}
    picks = {}
    for key, train_scope, test_scope in [("reverse", can & ~ranked, scope & ~base), ("all_up", can, scope)]:
        item, pick = compare(g, age, y == 1, folds, train_scope, pred, test_scope, proxy, actual)
        assert not (pick & (downmove | protected | actual)).any()
        res[key] = item
        picks[key] = pick
        print(
            parent["reference"],
            key,
            item["fold"],
            item["fixed"],
            item["harmed"],
            item["changed"],
            item["pooled"]["matched"],
            item["stratified"]["matched"],
            flush=True,
        )
    assert not (picks["reverse"] & ~picks["all_up"]).any()
    if early:
        return res, None
    start = actual.copy()
    if parent["advance"]:
        path = ev.ROOT / parent["packet"]["file"]
        assert me.sha(path) == parent["packet"]["sha256"]
        last = pd.read_csv(path)
        equal(last.PassengerId, order)
        equal(last.Transported, actual & ~downmove)
        start = last.Transported.to_numpy()
    pick = picks["reverse"]
    new = start | pick
    equal(new[protected], actual[protected])
    equal(new.astype(int) - start, pick)
    item = res["reverse"]
    promote = (
        min(item["fold"]) >= 0
        and min(item[k]["matched"][1] for k in ("pooled", "stratified")) > 0
        and pick.any()
    )
    packet = kv.archive(order, new, bool(promote), output=OUT / "reverse.csv")
    packet.update(
        include_down=parent["advance"], down=int((actual & ~new).sum()), up=int((~actual & new).sum())
    )
    return res, packet


def run():
    args, cell, _ = ev.stage.roster()
    a, _ = check(args, cell, True)
    b, packet = check(args, cell, False)
    report = dict(
        protocol=PROTOCOL,
        seed=md.SEED,
        draws=md.DRAWS,
        train_columns=md.TRAIN,
        test_columns=md.TEST,
        early=a,
        full=b,
        packet=packet,
        limits="Only upward edits contribute to this comparison. Same historical references, development rows and conditional transfer assumptions as the down rule. No leaderboard responses or test labels.",
    )
    (me.REPORT / "reverse_up.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
