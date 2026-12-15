"""Give every nearby order pair one common holdout and three separate holdouts."""

import json
import numpy as np
from catboost import CatBoostClassifier
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import joint_cabins as jc
from experiments.local_d15.full_roster import cv, sc, booking3_eval, CACHE

NAMES = ("joint", "apart", "one", "reverse")
SEED = 20270218


def schedule(g, links, m):
    # Each side is ordered by booking number. Assign earlier neighbors first.
    prior = {}
    for a, b in links:
        for i, j in zip(a, b, strict=True):
            prior.setdefault(j, []).append(i)
    rng = np.random.default_rng(SEED)
    orders = np.unique(g)
    cell = np.full(m, -1)
    for i, b in zip(orders, rng.random((len(orders), 9)).argsort(1), strict=True):
        colors = cell[prior.get(i, [])]
        cell[i] = next(c for c in b if c not in colors)
    a, b = cell // 3, cell % 3
    f = np.stack([a, b, (a + b) % 3, (a - b) % 3])
    f[:, cell < 0] = -1
    for u, v in links:
        cv.equal((f[:, u] == f[:, v]).sum(0), np.ones(len(u)))
        assert (cell[u] != cell[v]).all()
    return f


def teachers(design, g, y, f):
    p = np.full((4, len(y)), np.nan)
    for d, fold in enumerate(f[:, g]):
        for k in range(3):
            t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            assert not np.intersect1d(g[t], g[q]).size and np.isnan(p[d, q]).all()
            model = CatBoostClassifier(
                iterations=160,
                depth=5,
                learning_rate=0.07,
                thread_count=1,
                random_seed=441,
                verbose=False,
                allow_writing_files=False,
            )
            model.fit(design[t], y[t])
            p[d, q] = model.predict_proba(design[q], thread_count=1)[:, 1]
    assert ((p > 0) & (p < 1)).all()
    return p


def associations(joint, left, right):
    out = {}
    for name, keep in (("joint", joint), ("apart", ~joint)):
        a, b = left[keep], right[keep]
        out[name] = dict(
            n=len(a),
            product=round(float(np.mean(a * b)), 7),
            correlation=round(float(np.corrcoef(a, b)[0, 1]), 6),
        )
    return out


def fit(design, g, y, state, qg, quse, position=None):
    use, edges = state
    m = 1 + max(g.max(), qg.max())
    assert not np.intersect1d(g, qg).size
    available = np.zeros(m, bool)
    available[g] = True

    def select(edge):
        a, b = edge
        ok = available[a] & available[b]
        return a[ok], b[ok]

    links = [select(e) for e in edges[:2]]
    f = schedule(g, links, m)
    p = teachers(design, g, y, f)
    d = np.stack([jc.aggregate(g, use, y - a, m) for a in p])
    v = np.stack([jc.aggregate(g, use, a * (1 - a), m) for a in p])
    assert not d[:, qg].any()
    details = {}

    def estimate(edge, others=False, inspect=False):
        a, b = edge
        joint = f[:, a] == f[:, b]
        if inspect:
            gap = position[b] - position[a]
            for name, ix in [("all", gap > 0), ("two", gap == 2), ("three", gap == 3)]:
                details[name] = associations(joint[:, ix], d[:, a[ix]], d[:, b[ix]])
        take = ~joint if others else joint

        def moment(z):
            return (z[:, a][take] @ z[:, b][take]) / (3 if others else 1)

        return moment(d) / (16 + moment(v))

    main = estimate(links[0], inspect=position is not None)
    alt = estimate(links[0], others=True)
    one = estimate(links[1])
    shifts = []
    for a, b in edges[:2]:
        totals = np.zeros(m)
        avg = d.mean(0)
        np.add.at(totals, a, avg[b])
        np.add.at(totals, b, avg[a])
        shifts.append(totals[qg] * quse)
    broad, adj = shifts
    counts = [len(a) for a, _ in links]
    return np.stack([main * broad, alt * broad, one * adj, -main * broad]), dict(
        pairs=counts, beta=np.round([main, alt, one], 8).tolist(), **details
    )


def run():
    x, y, g, ids = cv.b.load_manifest()
    n = len(y)
    fold, final, _, hashes = sc.inputs(y, g, ids)
    use, edges = jc.geometry(x, g)
    design = np.c_[
        booking3_eval.inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)
    ]

    def predict(t, q, base, position=None):
        d, record = fit(design[t], g[t], y[t], (use[t], edges), g[q], use[q], position)
        assert not d[:, ~use[q]].any()
        return np.where(d == 0, base, expit(logit(base) + d)), record

    assert cv.b.sha256(CACHE) == json.loads((cv.REPORT / "full_roster.json").read_text())["sha256"]
    with np.load(CACHE) as z:
        cv.equal(ids[n:], z["ids"])
        test = z["combined"]
    pos = np.zeros(g.max() + 1)
    pos[g[use]] = x.CabinNumber.to_numpy()[use]
    pred, full = predict(np.arange(n), np.arange(n, len(g)), test, pos)
    assert full["all"]["joint"]["n"] == 1073
    print("all orders", full, flush=True)
    parts = []
    logs = {}
    for count, p in zip([6, 12], final[1:], strict=True):
        arms = np.full((len(NAMES), n), np.nan)
        logs[count] = []
        for k in range(count):
            t, q = np.flatnonzero(fold % count != k), np.flatnonzero(fold % count == k)
            arms[:, q], row = predict(t, q, p[q])
            logs[count].append(row)
        assert np.isfinite(arms).all()
        print("complete", count, flush=True)
        parts.append((p, arms))
    stats, ok = cv.up.sleep_propensity.assess(y, g, parts, NAMES)
    blocks, ok2 = cv.up.sleep_propensity.assess(y, (g - 1) // 128, parts, NAMES)
    wrong = ~((final[1:] >= 0.5) == y).any(0)
    for j, key in enumerate(NAMES):
        p = np.stack([v[j] for _, v in parts])
        good = (p >= 0.5) == y
        r = stats[key]
        cv.equal(good.sum(1) - [7497, 7496], np.subtract(r["fixed"], r["harmed"]))
        r.update(
            correct=good.sum(1).tolist(),
            common_rescued_both=int((wrong & good.all(0)).sum()),
            block_net=blocks[key]["net"],
            block_log=blocks[key]["log_gain"],
            test_flips=int(((pred[j] >= 0.5) != (test >= 0.5)).sum()),
        )
        print(key, r["correct"], r["by_split_log_gain"], r["test_flips"])
    r = stats["joint"]
    result = dict(
        protocol="ab21f543",
        sources=hashes,
        seed=SEED,
        beta_names=NAMES[:3],
        pair_counts=["two_three", "one"],
        full=full,
        training=logs,
        results=stats,
        advance=bool(
            ok and ok2 and min(np.subtract(r["fixed"], r["harmed"])) > 0 and min(r["by_split_log_gain"]) > 0
        ),
        limits="Conditional on development choices. Per-pair training sets differ across the four assignments. Only the within-fold covariance term uses jointly held pairs. Full-data fits never inform validation.",
    )
    (cv.REPORT / "balanced_cabins.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
