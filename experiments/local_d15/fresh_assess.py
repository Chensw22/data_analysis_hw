"""Score the fixed route and Europa changes on the separately generated order split."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import fresh_orders as fresh, route_europa as re
from experiments.local_d15.route_europa import ed, rb, fr, ac, equal

cv = fr.cv
PATH = fresh.OUT / "replay.npz"
MODES = ("both", "route", "europa")


def predictions(args, fold):
    x, y, g, ids = args
    n = len(y)
    cell = cv.at.profiles(x, g)[0]
    digest = cv.up.ar.tables(x, g)[1]
    raw, aligned, peak, unused = cv.read_bases(*args, fold, cell, digest, out=fresh.OUT, nested=False)
    assert unused is None
    price = cv.price_signal(y, g, fold, aligned, cv.up.pooled_states.design(x, g))
    shift, bill = fr.ss.extras(x, y, g, ids, fold)
    stages = cv.replay.crossfit(*args, fold, raw)
    base = fr.ss.assemble(stages, raw, price, shift, bill)[-1]
    i, h, designs, pay, options = re.inputs(args)
    new_bill = rb.rx.dt.ft.update_bill(x, y, g, fold, pay, options[1])
    target = np.flatnonzero((i < n) & (h == 2))
    scores = ed.panel(i, designs, np.flatnonzero(i < n), target, fold, g, y)
    route, both = re.combine(base, np.stack([bill, new_bill]), i[target], scores)
    eu = base.copy()
    eu[i[target]] = both[i[target]]
    assert not ((eu != base) & (route != base)).any()
    equal(both, np.where(eu != base, eu, route))
    assert ((base > 0) & (base < 1)).all()
    return dict(
        ids=ids[:n],
        fold=fold,
        bases=np.stack(raw),
        aligned=aligned,
        price=price,
        shift=shift,
        bill_estimate=bill,
        route_bill=new_bill,
        europa_index=i[target],
        europa_models=scores,
        **stages,
        original=base,
        route=route,
        europa=eu,
        both=both,
    ), peak


def metrics(y, f, probs, mask):
    hits = (probs >= 0.5) == y
    logs = np.log(np.where(y, probs, 1 - probs))
    delta = hits[1:].astype(int) - hits[0]
    gain = logs[1:] - logs[0]
    equal(delta[0], delta[1] + delta[2])
    np.testing.assert_allclose(gain[0], gain[1] + gain[2], atol=1e-12, rtol=0)

    def score(t):
        return dict(
            n=int(t.sum()),
            correct=hits[:, t].sum(1).tolist(),
            fixed=(delta[:, t] == 1).sum(1).tolist(),
            harmed=(delta[:, t] == -1).sum(1).tolist(),
            net=delta[:, t].sum(1).tolist(),
            log_gain=gain[:, t].sum(1).round(6).tolist(),
        )

    full = score(np.ones(len(y), bool))
    split = [score(f == k) for k in range(4)]
    for key in ("correct", "fixed", "harmed", "net"):
        equal(np.sum([v[key] for v in split], axis=0), full[key])
    return dict(total=full, by_fold=split, missed_all=score(mask[0]), correct_all=score(mask[1]))


def report(args, fold, data):
    x, y, g, ids = args
    n = len(y)
    with np.load(fr.tw.OUT / "replay.npz") as z:
        f = fr.tw.folds(g, n)
        votes = np.vstack(list(ac.sm.vote_groups(z, y, g, ids, f).values()))
    source = rb.om.OUT / "combined.npz"
    assert rb.me.sha(source) == rb.report("other_missing")["sha256"]
    with np.load(source) as z:
        equal(z["ids"], ids[:n])
        votes = np.vstack((votes, z["combined"]))
    valid = np.isfinite(votes)
    good = (votes >= 0.5) == y
    mask = ~(valid & good).any(0), ~(valid & ~good).any(0)
    equal([len(votes), mask[0].sum()], [27, 663])
    probs = np.stack([data[k] for k in ("original", *MODES)])
    summary = metrics(y, fold, probs, mask)
    scores = summary["total"]
    keep = min(scores["net"]) >= 0 and scores["net"][0] > 0 and scores["log_gain"][0] > 0
    for name, groups in (("order", g[:n]), ("block", (g[:n] - 1) // 128)):
        parts = [(probs[0], probs[1:])]
        result, _ = cv.up.sleep_propensity.assess(y, groups, parts, MODES)
        for j, k in enumerate(MODES):
            equal(scores["net"][j], result[k]["net"][0])
            np.testing.assert_allclose(scores["log_gain"][j], result[k]["log_gain"][0], atol=0.00051, rtol=0)
        summary[name] = result
    stable = (
        keep and min(summary[s]["both"][k][1] for s in ("order", "block") for k in ("net", "log_gain")) > 0
    )
    print(scores, summary["by_fold"], "direction", keep, "stable", stable, flush=True)
    return dict(
        summary,
        methods=MODES,
        baseline="original",
        direction=bool(keep),
        stable=bool(stable),
        accuracy=float(scores["correct"][1] / n),
        short_of_98=int(np.ceil(0.98 * n)) - scores["correct"][1],
    )


def run():
    overlaps = fresh.verify()
    args = cv.b.load_manifest()
    _, y, g, ids = args
    fold = fresh.folds(g, len(y))
    data, peak = predictions(args, fold)
    if not PATH.exists():
        tmp = PATH.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(PATH)
    with np.load(PATH) as z:
        for k, val in data.items():
            equal(z[k], val)
    results = report(args, fold, data)
    sources = {p.name: rb.me.sha(p) for p in sorted(fresh.OUT.glob("*.npz")) if p != PATH}
    assert len(sources) == 4 * (len(cv.b.SEEDS) + 2 + 6)
    record = dict(
        protocol=fresh.PROTOCOL,
        recipe=re.PROTOCOL,
        seed=fresh.SEED,
        overlap=overlaps,
        weights=cv.b.WEIGHT,
        peak_mib=peak,
        cache=str(PATH.relative_to(rb.ev.ROOT)),
        sha256=rb.me.sha(PATH),
        files=sources,
        bytes=sum(p.stat().st_size for p in fresh.OUT.glob("*.npz")),
        **results,
        limits="New partition of previously inspected passengers, not a fresh sample. Same-order exclusions apply throughout model fitting. Prior consensus is used only after prediction.",
    )
    (cv.REPORT / "fresh_assess.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
