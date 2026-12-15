"""Estimate the effect of resolving a missing planet from the order or a different order."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.bills_d14 import run as trees
from experiments.local_d15 import proper_scores as ps

cv = ps.cv
PROTOCOL = "1c43bf21"
NAMES = ("combined", "order", "surname_increment", "route_only", "planet_only", "refit")
SEEDS = (1401, 1402)


def planets(x, g, ids):
    assert "Transported" not in x and "Name" not in x
    names = pd.concat(
        [
            pd.read_csv(trees.ROOT / f"data/official/{tag}.csv", usecols=["Name", "PassengerId"])
            for tag in ("train", "test")
        ],
        ignore_index=True,
    )
    cv.equal(names.PassengerId.to_numpy(), ids)
    surname = names.Name.str.split().str[-1]
    home = x.HomePlanet
    known = home.notna()
    # A lookup is supported by an original registration in a DIFFERENT order.
    source = pd.DataFrame(dict(key=surname, order=g, home=home)).dropna().drop_duplicates()
    assert source.groupby("key").home.nunique().max() == 1
    assert home.groupby(g).nunique().max() == 1
    first = source.drop_duplicates("key").set_index("key")
    last = source.drop_duplicates("key", keep="last").set_index("key")
    same = surname.map(first.order) == g
    other = surname.map(first.order).where(~same, surname.map(last.order))
    inferred = surname.map(first.home).where(~same, surname.map(last.home)).where(other != g)
    assert not (inferred.notna() & (other == g)).any()
    eligible = home.groupby(surname).transform("count") > home.groupby([surname, g]).transform("count")
    cv.equal(inferred.notna(), eligible)
    validation = known & inferred.notna()
    cv.equal(inferred[validation].to_numpy(), home[validation].to_numpy())
    within = home.fillna(home.groupby(g).transform("first"))
    filled = within.fillna(inferred)
    cv.equal(filled[known], home[known])
    return within, filled, validation


def restored(x, g, ids, n):
    within, filled, validation = planets(x, g, ids)
    known = x.HomePlanet.notna()
    raw = cv.at.profiles(x, g)[0]
    local = x.assign(HomePlanet=within)
    final = x.assign(HomePlanet=filled)
    cv.equal(raw, cv.at.profiles(local, g)[0])
    changed = cv.at.profiles(final, g)[0]
    active = (~known & filled.notna()).to_numpy(bool)
    switched = raw != changed
    assert not (switched & ~active).any()

    def counts(mask):
        return [int(mask[:n].sum()), int(mask[n:].sum())]

    stats = dict(
        verified=counts(validation),
        missing=counts(~known),
        order=counts(~known & within.notna()),
        surname=counts(within.isna() & filled.notna()),
        remaining=counts(filled.isna()),
        switch=counts(switched),
    )
    cv.equal(list(stats.values()), [[7952, 3902], [201, 87], [90, 41], [103, 41], [8, 5], [22, 9]])
    region = np.eye(6)
    a, b, c = [trees.table(ids, frame=d) for d in (x, local, final)]
    cv.equal(a[~active], c[~active])
    D = np.stack([np.c_[A, region[h]] for A, h in ((a, raw), (b, raw), (c, changed), (a, changed), (c, raw))])
    return D, active, switched, stats


def effects(D, t, query, labels):
    m, _, width = D.shape
    batch = D[:, query].reshape(-1, width)
    scores = []
    for seed in SEEDS:
        original = trees.model(D[0, t], labels, seed)
        s = trees.prediction(original, batch).reshape(m, -1)
        new = trees.model(D[2, t], labels, seed)
        scores.append(np.vstack([s, trees.prediction(new, D[2, query])]))
    a, b, c, d, e, fit = np.mean(scores, axis=0)
    return np.stack([c - a, b - a, c - b, d - a, e - a, fit - a])


def panel(D, y, g, active, ref, splits):
    rows = np.flatnonzero(active)
    assert len(ref) == len(active)
    out = np.tile(ref, (len(NAMES), 1))
    assigned = np.zeros(len(ref), int)
    offset = len(g) - len(ref) if len(ref) != len(y) else 0
    for t, q in splits:
        assert t.max() < len(y) and not np.intersect1d(g[t], g[q + offset]).size
        use = q[active[q]]
        if not len(use):
            continue
        diff = effects(D, t, use + offset, y[t])
        np.testing.assert_allclose(diff[0], diff[1] + diff[2], rtol=0, atol=1e-12)
        out[:, use] = expit(logit(ref[use]) + 0.5 * diff)
        assigned[use] += 1
    cv.equal(assigned, active.astype(int))
    assert ((out > 0) & (out < 1)).all()
    cv.equal(out[:, ~active], np.tile(ref[~active], (len(NAMES), 1)))
    np.testing.assert_allclose(
        logit(out[0, rows]) - logit(ref[rows]),
        logit(out[1, rows]) + logit(out[2, rows]) - 2 * logit(ref[rows]),
        atol=1e-8,
        rtol=0,
    )
    return out


def run():
    args, names, folds, current, _, _, sources = ps.references()
    x, y, g, ids = args
    n = len(y)
    D, active, switched, coverage = restored(x, g, ids, n)
    print(coverage, flush=True)
    parts = []
    detail = {}
    for name, f, ref in zip(names, folds, current, strict=True):
        pairs = ((np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f))
        out = panel(D, y, g, active[:n], ref, pairs)
        parts.append((ref, out))
        detail[name] = {
            k: ps.po.paired(y, mask[:n], ref, out[0])
            for k, mask in (("switch", switched), ("same", active & ~switched))
        }
        cv.equal(
            sum(s["net"] for s in detail[name].values()), ps.po.paired(y, slice(None), ref, out[0])["net"]
        )
        print(name, detail[name], flush=True)
    report = ps.evaluate(args, folds, names, parts, NAMES)
    r = ps.rb.report("route_europa")
    assert sources["route_europa"] == r["sha256"]
    with np.load(trees.ROOT / r["cache"]) as z:
        cv.equal(z["ids"], ids)
        ref = z["full"]
    test = panel(D, y, g, active[n:], ref, [(np.arange(n), np.arange(len(ref)))])
    up = (test >= 0.5) & (ref < 0.5)
    down = (test < 0.5) & (ref >= 0.5)
    live = dict(
        up=up.sum(1).tolist(),
        down=down.sum(1).tolist(),
        switched=((up | down) & switched[n:]).sum(1).tolist(),
    )
    report.update(
        protocol=PROTOCOL,
        sources=sources,
        methods=NAMES,
        panels=names,
        seeds=SEEDS,
        coverage=coverage,
        detail=detail,
        formal=live,
        limits="Surname lookup reads visible registration fields only. Validation partitions share passengers. No test labels or uploads.",
    )
    print(live, flush=True)
    (cv.REPORT / "origin_restore.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
