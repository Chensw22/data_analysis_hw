"""Check whether the next room number on E predicts Mars sleepers' outcomes."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import cryosleep
from experiments.local_d15 import previous_solo as prev
from experiments.local_d15.previous_solo import REPEAT, cv, sc, rn

PROTOCOL = "f1c419dd"
NAMES = ("next", "previous", "two", "shopping", "food", "complete")


def features(x, g):
    assert "Transported" not in x and "Name" not in x
    target = cryosleep.groups(x, g)[0]
    eligible = x.Deck.eq("E").to_numpy(bool, na_value=False)
    rows = np.flatnonzero(target)
    pos = x.CabinNumber.fillna(-1).to_numpy(int)
    side = x.Side.fillna("?").to_numpy()
    assert (pos[eligible] >= 0).all() and np.isin(side[eligible], ["S", "P"]).all()
    food, shopping = x[["FoodCourt", "ShoppingMall"]].to_numpy(float).T
    positive = (food > 0) | (shopping > 0)
    complete = eligible & np.isfinite(food + shopping)
    out = np.zeros((len(g), len(NAMES)))
    population = None
    for j, (shift, flag, donors) in enumerate(
        [
            (1, positive, eligible),
            (-1, positive, eligible),
            (2, positive, eligible),
            (1, shopping > 0, eligible),
            (1, food > 0, eligible),
            (1, positive, complete),
        ]
    ):
        r = np.flatnonzero(donors)
        same = (side[rows, None] == side[r]) & (g[rows, None] != g[r])
        adjacent = same & ((pos[rows, None] + shift) == pos[r])
        counts = adjacent.sum(1)
        out[rows, j] = (adjacent @ (flag[r].astype(float) - flag[r].mean())) / np.sqrt(1 + counts)
        if j == 0:
            population = counts
    return out, rows, side, population


def repeat(args, name, fold, ref, z):
    x, y, g, ids = args
    out = np.tile(ref, (len(NAMES), 1))
    seen = np.zeros(len(y), bool)
    for k, (t, q, teacher) in enumerate(rn.signed_tariff.teachers(name, x, y, g, ids, fold)):
        cv.equal(t, np.flatnonzero(fold != k))
        cv.equal(q, np.flatnonzero(fold == k))
        assert not np.intersect1d(g[t], g[q]).size and not seen[q].any()
        seen[q] = True
        for j, a in enumerate(z.T):
            fit = t[a[t] != 0]
            active = q[a[q] != 0]
            beta = sc.fit(a[fit, None], logit(teacher[a[t] != 0]), y[fit])
            out[j, active] = expit(logit(ref[active]) + a[active] * beta[0])
    assert seen.all()
    return ref, out


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    n = len(y)
    f, final, _, sha = sc.inputs(y, g, ids)
    z, rows, side, pop = features(x, g)
    coverage = []
    for mask in (rows < n, rows >= n):
        i = rows[mask]
        v = z[i, 0]
        coverage.append(
            dict(
                n=len(i),
                bookings=len(np.unique(g[i])),
                neighbors=np.bincount(pop[mask]).tolist(),
                positive=int((v > 0).sum()),
                negative=int((v < 0).sum()),
            )
        )
    cv.equal([[a["n"], a["positive"], a["negative"]] for a in coverage], [[100, 62, 36], [55, 37, 18]])
    print(coverage, flush=True)
    inner = (y - final[1:]) @ z[:n]
    np.testing.assert_allclose(inner[:, 0], [5.091, 5.105], atol=0.001, rtol=0)
    designs = [np.broadcast_to(a[:n, None], (3, n, 1)) for a in z.T]
    parts = [sc.predict(y, g, f, final, designs, m)[0] for m in (6, 12)]
    old, _ = prev.ac.ct.summarize(y, g, final, parts, cv.at.profiles(x, g)[0][:n] < 4, NAMES)
    yy, groups, p, names, folds, hashes = prev.po.load()
    cv.equal(yy, y)
    cv.equal(groups, g[:n])
    cv.equal(hashes, sha)
    order = np.unique(groups, return_inverse=True)[1]
    others = []
    for name in REPEAT:
        j = names.index(name)
        others.append(repeat(args, name, folds[j, order], p[j], z))
    stats, ok = cv.up.sleep_propensity.assess(y, g, others, NAMES)
    blocks, b = cv.up.sleep_propensity.assess(y, (g - 1) // 128, others, NAMES)
    for key, v in stats.items():
        v["nets"] = np.subtract(v["fixed"], v["harmed"]).tolist()
        for metric in ("net", "log_gain"):
            v["block_" + metric] = blocks[key][metric]
        print(key, v["nets"], v["by_split_log_gain"], flush=True)
    a = old["next"]
    m = stats["next"]
    passed = (
        ok
        and b
        and min(a["net_by_split"] + a["by_split_log_gain"]) > 0
        and min(m["nets"] + m["by_split_log_gain"]) >= 0
    )
    contrib = {}
    for key, pair in zip(("six", "twelve", *REPEAT), parts + others, strict=True):
        ref, out = pair
        cv.equal((ref[None, :] >= 0.5) & (z[:n].T == 0), (out >= 0.5) & (z[:n].T == 0))
        contrib[key] = prev.contributions(pair, y, groups, side[:n], x.Age.to_numpy(float)[:n])
    report = dict(
        protocol=PROTOCOL,
        sources=sha,
        coverage=coverage,
        inner_products=inner.round(5).tolist(),
        exploratory=old,
        replication_order=REPEAT,
        replication=stats,
        contributions=contrib,
        advance=bool(passed),
        limits="The direction, region and spending fields were selected after exploration. All partitions share passenger outcomes.",
    )
    (cv.REPORT / "mars_next.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
