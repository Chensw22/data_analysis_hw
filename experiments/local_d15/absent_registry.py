"""Use bill likelihood to integrate absent age and route in the transport model."""

import json
import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import fare_registry as fr
from experiments.local_d15 import age_information as ai

fs, cv, tr, aa, ta, ps = ai.fs, ai.cv, ai.tr, ai.aa, ai.ta, ai.ps
PROTOCOL = "eee8fa57"
ROUTES = ("55 Cancri e", "PSO J318.5-22", "TRAPPIST-1e")
NAMES = ("joint", "no_bill", "route", "age", "original_age", "zero", "paid", "half")


def likelihood(x, g, ids, r):
    assert "Transported" not in x
    linked = fr.graph()
    cv.equal(ids, linked[0])
    home = linked[-2]
    orders, inv = np.unique(g, return_inverse=True)
    f = (np.random.default_rng(fr.pt.SEED).permutation(len(orders)) % 4)[inv]
    fees = x[fr.FEES].to_numpy(float)
    age = np.where(x.Age.isna(), -1, np.digitize(x.Age, [18, 25]))
    previous = json.loads((fr.REPORT / "fare_registry.json").read_text())
    table = np.ones((len(g), 3, 3))
    diagnostics = {}
    priced = np.zeros(len(g), bool)
    for h, group in enumerate((0, 2)):
        i = np.flatnonzero((home == group) & (fees.sum(1) > 0))
        b, s = fr.ap.joint_prices.amounts(fees[i], fr.ap.joint_prices.missing_share.ALPHA[h], True)
        d, p, w = fr.distribution(h, g[i], 1000 * np.log(b), 1000 * s / b, age[i], r[i], f[i])
        weight = d * w[:, :, None, None]
        name = fr.ap.HOME[h]
        diagnostics[name] = fr.masked(weight, p, age[i], r[i])
        assert diagnostics[name] == previous["masked"][name]
        table[i] = weight.sum(1)
        priced[i] = True
        print(name, diagnostics[name], flush=True)
    return table, home, diagnostics, priced


def setup(args, cell, sources):
    x, y, g, ids = args
    n = len(y)
    r = pd.Categorical(x.Destination, categories=ROUTES).codes
    age, live, _, b, _ = ai.priors(args, cell, sources)
    X, col = aa.design(x, g)
    categories = pd.get_dummies(
        x[["HomePlanet", "Deck", "CryoSleep", "VIP", "Destination"]], dummy_na=True, dtype=float
    )
    dest = np.flatnonzero(categories.columns.str.startswith("Destination_"))
    cv.equal(X[:, dest], np.eye(4)[r])
    L, h, info, priced = likelihood(x, g, ids, r)
    f = ta.visible()[5]
    known = (r >= 0) & (b < 5)
    group = (h + 1) * 2 + (cell < 4)
    route = np.zeros((len(g), 5, 3))
    for k in range(5):
        t = np.flatnonzero(known & (f != k))
        q = np.flatnonzero(f == k)
        assert not np.intersect1d(g[t], g[q]).size
        freq = np.bincount(15 * group[t] + 3 * b[t] + r[t], minlength=120).reshape(8, 5, 3) + 0.5
        route[q] = ta.normalize(freq)[group[q]]
    miss = b == 5
    absent = r < 0
    assert live[miss].all()
    active = miss | absent
    a = np.where(miss[:, None], age, np.eye(5)[np.minimum(b, 4)])
    routes = (r[:, None] < 0) | (r[:, None] == np.arange(3))
    base = a[:, :, None] * route * routes[:, None, :]
    mass = np.stack([base * L[:, [0, 0, 0, 1, 2]], base], axis=0)
    mass = mass / mass.sum((2, 3), keepdims=True)
    assert np.isfinite(mass).all()
    np.testing.assert_allclose(mass[:, known].max((2, 3)), 1.0, atol=1e-12)
    np.testing.assert_allclose(mass[0, ~priced], mass[1, ~priced], atol=1e-12)
    info["coverage"] = {}
    for key, m in (
        ("age", miss),
        ("route", absent),
        ("either", active),
        ("both", miss & absent),
        ("bill", active & priced),
    ):
        info["coverage"][key] = [int(m[:n].sum()), int(m[n:].sum())]
    print(info["coverage"], flush=True)
    return (X, col, dest, mass, a, miss, absent), info


def predict(design, g, t, q, labels, check):
    X, col, dest, mass, a, miss, absent = design
    assert not np.intersect1d(g[t], g[q]).size and len(labels) == len(t)
    tree = aa.CatBoostClassifier(
        iterations=160,
        depth=5,
        learning_rate=0.07,
        random_seed=441,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    tree.fit(X[t], labels)
    age = X[t, col]
    grid = np.arange(80)
    band = ta.band(grid)
    freq = np.bincount(age[np.isfinite(age)].astype(int), minlength=80)
    W = ta.normalize(freq * (np.arange(5)[:, None] == band))
    # Given ages have a point mass at the reported year, missing ages use training frequencies.
    years = W[band, np.arange(len(grid))]
    w = np.where(miss[q, None], years[None, :], X[q, col, None] == grid)
    joint = mass[:, q][:, :, band, :] * w[None, :, :, None]
    np.testing.assert_allclose(joint.sum((2, 3)), 1, rtol=0, atol=1e-12)
    j, v, d = np.nonzero(joint[0])
    assert np.array_equal(joint[0] > 0, joint[1] > 0)
    target = X[q[j]].copy()
    target[:, col] = v
    target[:, dest] = np.eye(4)[d]
    raw = tree.predict_proba(X[q], thread_count=1)[:, 1]
    scores = tree.predict_proba(target, thread_count=1)[:, 1]
    mix = np.stack([np.bincount(j, weights=scores * m[j, v, d], minlength=len(q)) for m in joint])

    # Standalone substitutions preserve a second missing field on the original entry.
    def single(columns):
        altered = target.copy()
        altered[:, columns] = X[q[j]][:, columns]
        p = tree.predict_proba(altered, thread_count=1)[:, 1]
        return np.bincount(j, weights=p * joint[0, j, v, d], minlength=len(q))

    route = single(col)
    age_only = single(dest)
    np.testing.assert_allclose(route[~miss[q]], mix[0, ~miss[q]], rtol=0, atol=1e-12)
    np.testing.assert_allclose(age_only[~absent[q]], mix[0, ~absent[q]], rtol=0, atol=1e-12)
    ii = np.flatnonzero(miss[q])
    A = np.repeat(X[q[ii]], 80, axis=0)
    A[:, col] = np.tile(grid, len(ii))
    original = raw.copy()
    age_pred = tree.predict_proba(A, thread_count=1)[:, 1].reshape(len(ii), 80) @ W.T
    original[ii] = (a[q[ii]] * age_pred).sum(1)
    if check:
        for k in range(min(8, len(q))):
            direct = np.bincount(
                3 * band[v[j == k]] + d[j == k], weights=scores[j == k] * w[k, v[j == k]], minlength=15
            ).reshape(5, 3)
            np.testing.assert_allclose((mass[:, q[k]] * direct).sum((1, 2)), mix[:, k], atol=1e-12, rtol=0)
    return raw, np.vstack([mix, np.where(absent[q], route, raw), np.where(miss[q], age_only, raw), original])


def apply(design, g, y, cell, r, plans, check):
    active = design[-1] | design[-2]
    bank = np.tile(r, (len(NAMES), 1))
    for t, query in plans:
        q = query[active[query]]
        assert max(t) < len(y) and not np.intersect1d(g[t], g[query]).size
        raw, posterior = predict(design, g, t, q, y[t], check)
        shift = logit(posterior) - logit(raw)
        delta = np.vstack([shift, shift[0] * (cell[q] >= 4), shift[0] * (cell[q] < 4), 0.5 * shift[0]])
        bank[:, q] = tr.shift(r[q], delta)
    assert ((bank > 0) & (bank < 1)).all()
    return bank


def run():
    args, cell, panels, folds, ref, sources, z = fs.references()
    x, y, g, ids = args
    n = len(y)
    design, aux = setup(args, cell, sources)
    old = fs.rb.report("age_information")["order"]["missing"]
    parts = []
    for j, (name, f, r) in enumerate(zip(panels, folds, ref, strict=True)):
        plans = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f)]
        pred = apply(design, g, y, cell, r, plans, j == 0)
        check = ps.po.paired(y, slice(None), r, pred[4])
        cv.equal([check["fixed"], check["harmed"]], [old["fixed"][j], old["harmed"][j]])
        assert abs(check["log_gain"] - old["by_split_log_gain"][j]) < 0.00006
        parts.append((r, pred))
        print(name, ps.po.paired(y, slice(None), r, pred[0]), flush=True)
    r = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    test = apply(design, g, y, cell, r, [(np.arange(n), np.arange(n, len(g)))], False)
    result = tr.assess(args, cell, panels, folds, ref, z, parts, NAMES)
    result.update(
        protocol=PROTOCOL,
        panels=panels,
        methods=NAMES,
        sources=sources,
        aux=aux,
        formal=tr.formal(r[n:], test[:, n:], z),
        limits="No transport information used to infer age or route. Only actual missing entries integrated. Test decisions unscored.",
    )
    print(result["formal"], flush=True)
    (cv.REPORT / "absent_registry.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
