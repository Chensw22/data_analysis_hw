"""Estimate two possible initial prices using only other orders' visible bills."""

import json
import numpy as np
from scipy.sparse import csr_matrix
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
from experiments.local_d14 import booking3, booking3_eval, late_transfer, bill_response, bill_registration
from experiments.local_d14.roster_contrasts import FEES, REPORT
from experiments.solo_zones_d14.affinity import inputs

SEED = 20270125
ARMS = ("raw", "iterated", "first", "uniform", "shifted")
PANELS = ("aligned", "new", "block")


def kernel(b, k, g, age, route, delta):
    scale = np.exp(-delta * np.arange(2))
    u = (b[:, None] * scale).ravel()
    var = (k[:, None] * scale**2 / 12).ravel()
    order = np.argsort(u)
    low = np.searchsorted(u[order], u - 6)
    high = np.searchsorted(u[order], u + 6, side="right")
    sizes = high - low
    r = np.repeat(np.arange(len(u)), sizes)
    idx = np.arange(len(r)) + np.repeat(high - np.cumsum(sizes), sizes)
    c = order[idx]
    ok = g[r // 2] != g[c // 2]
    r, c = r[ok], c[ok]
    std2 = var[r] + var[c] + 0.04
    base = np.exp(-0.5 * (u[r] - u[c]) ** 2 / std2) / np.sqrt(2 * np.pi * std2)
    w = np.full(len(r), 0.2)
    for a in (age, route):
        v = a[r // 2]
        w += 0.4 * ((v >= 0) & (v == a[c // 2]))

    def matrix(v):
        return csr_matrix((v, (r, c)), shape=(len(u), len(u)))

    return matrix(w * base), matrix(base), scale


def iterate(kernel, scale, fold):
    out = np.full((2, len(fold)), np.nan)
    for h in range(4):
        q = fold == h
        weights = np.full((len(fold), 2), 0.5)
        for j in range(12):
            weights[q] = 0
            value = ((kernel @ weights.ravel()).reshape(-1, 2) + 0.02) * scale
            if j in (0, 11):
                out[int(j == 0), q] = np.log(value[q, 1] / value[q, 0])
            weights = 0.5 * (weights + value / value.sum(1, keepdims=True))
    assert np.isfinite(out).all()
    return out


def design(x, g):
    assert "Transported" not in x
    cost = x[FEES].to_numpy(float)
    k = (cost > 0).sum(1)
    b = cost.sum(1) + 0.5 * k
    age, _, route = bill_registration.categories(x)
    orders, code = np.unique(g, return_inverse=True)
    fold = (np.random.default_rng(SEED).permutation(len(orders)) % 4)[code]
    groups = {}
    columns = np.full((len(g), 4), np.nan)
    for home, (delta, _) in bill_response.STEPS.items():
        i = groups[home] = np.flatnonzero((b > 0) & x.HomePlanet.eq(home).fillna(False).to_numpy(bool))
        args = (b[i], k[i], g[i], age[i], route[i])
        mat, uniform, scale = kernel(*args, delta)
        columns[i, :2] = iterate(mat, scale, fold[i]).T
        columns[i, 2] = iterate(uniform, scale, fold[i])[0]
        mat, _, scale = kernel(*args, delta + 0.01)
        columns[i, 3] = iterate(mat, scale, fold[i])[0]
    return groups, columns


def panel(key, x, y, g, ids, groups, designs):
    f, p, _ = late_transfer.inputs(key, ids, g, len(y))
    pred = np.full((len(designs), len(y)), np.nan)
    for h in np.unique(f):
        assert not np.intersect1d(g[: len(y)][f == h], g[: len(y)][f != h]).size
        for z in groups.values():
            i = z[z < len(y)]
            t, q = i[f[i] != h], i[f[i] == h]
            for j, mat in enumerate(designs):
                tree = CatBoostClassifier(
                    depth=5,
                    iterations=250,
                    random_seed=441,
                    learning_rate=0.06,
                    thread_count=1,
                    allow_writing_files=False,
                    verbose=False,
                )
                tree.fit(mat[t], y[t])
                pred[j, q] = tree.predict_proba(mat[q], thread_count=1)[:, 1]
    active = np.sort(np.concatenate(list(groups.values())))
    i = active[active < len(y)]
    assert len(i) == len(np.unique(i)) and np.isfinite(pred[:, i]).all()
    raw = pred[0, i]
    parent = p[i]

    def score(a, b):
        r = booking3_eval.summary(y[i], g[i], f[i], a, b)
        return {k: r[k] for k in ("fixed", "harmed", "net", "log_gain", "by_fold", "correct")} | dict(
            interval=r["orders"]["interval"]
        )

    def mix(a):
        return 0.75 * parent + 0.25 * a

    out = dict(
        rows=len(i),
        raw=int(((raw >= 0.5) == y[i]).sum()),
        food_density=int(((parent >= 0.5) == y[i]).sum()),
        blend_raw=score(parent, mix(raw)),
    )
    for name, values in zip(ARMS[1:], pred[1:], strict=True):
        est = values[i]
        out[name] = dict(
            direct=score(raw, est), blend=score(parent, mix(est)), blend_over_raw=score(mix(raw), mix(est))
        )
    print(
        key,
        out["raw"],
        out["food_density"],
        {k: [(r["net"], r["log_gain"]) for r in out[k].values()] for k in ARMS[1:]},
        flush=True,
    )
    return out


def run():
    x, y, g, ids = booking3.load_manifest()
    groups, columns = design(x, g)
    a = np.c_[inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)]
    arms = [a] + [np.c_[a, v] for v in columns.T]
    panels = {key: panel(key, x, y, g, ids, groups, arms) for key in PANELS}
    promote = all(
        r["iterated"][kind][m] > 0
        for r in panels.values()
        for kind in ("direct", "blend")
        for m in ("net", "log_gain")
    )
    report = dict(
        protocol="74b7b6cb",
        seed=SEED,
        eligible=promote,
        panels=panels,
        limits="Development labels reused across order partitions. Unlabeled price matching uses public roster fields only.",
    )
    (REPORT / "two_prices.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
