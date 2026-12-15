"""Weight predictions by the availability of nearby bookings in each training roster."""

import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from experiments.local_d15 import fore_section as fs

ps, cv = fs.ps, fs.cv
PROTOCOL = "22264d51"
NAMES = ("near64", "near16", "near256", "global", "uniform", "twelvefold")
K = (64, 16, 256)
SEED = 20270323


def coordinates(x, g):
    assert "Transported" not in x and "Name" not in x
    _, space, age, _ = ps.lin.registration(x, g)
    cats = ["CryoSleep", "HomePlanet", "Destination", "Deck", "Side"]
    codes = pd.get_dummies(x[cats].fillna("?"), dtype=float).to_numpy()
    fees = x[[*ps.lin.FEES, "TotalPaid"]].to_numpy(float)
    return np.c_[
        codes / np.sqrt(2),
        age / np.sqrt(2),
        x.Age.fillna(29) / 20,
        x.Age.isna().to_numpy(float),
        space[:, 0],
        np.log(x.BookingSize),
        np.isnan(fees) * 0.5,
        np.arcsinh(np.nan_to_num(fees) / 250),
    ]


def neighbors(x, g, cell, n):
    X = coordinates(x, g)
    near = np.empty((len(g), max(K)), dtype=int)
    for h in range(6):
        target = np.flatnonzero(cell == h)
        bank = target[target < n]
        bank = bank[np.argsort(g[bank], kind="stable")]
        groups, first = np.unique(g[bank], return_index=True)
        assert len(groups) > max(K)
        for start in range(0, len(target), 128):
            q = target[start : start + 128]
            raw = cdist(X[q], X[bank], "sqeuclidean")
            d = np.minimum.reduceat(raw, first, axis=1)
            d[g[q, None] == groups] = np.inf
            use = np.argsort(d, axis=1, kind="stable")[:, : max(K)]
            near[q] = bank[first[use]]
        for i in [target[0], target[-1]]:
            order = {}
            for j in bank:
                if g[i] != g[j]:
                    gap = np.sum((X[j] - X[i]) ** 2)
                    order[g[j]] = min(gap, order.get(g[j], np.inf))
            # Ties between equidistant bookings can differ at floating-point precision.
            actual = np.array([order[m] for m in g[near[i]]])
            np.testing.assert_allclose(actual, np.sort(list(order.values()))[: max(K)], atol=1e-10, rtol=0)
    assert np.all(near < n) and np.all(cell[near] == cell[:, None])
    assert not np.any(g[near] == g[:, None]) and np.all(np.diff(np.sort(g[near], axis=1)) > 0)
    return near


def minimize(H):
    """Active faces of the probability simplex, with an exhaustive fallback."""
    m, d, _ = H.shape
    on = np.ones((m, d), bool)
    w = np.zeros((m, d))
    use = np.arange(m)
    for _ in range(d):
        a = on[use]
        t = H[use] * a[:, :, None] * a[:, None, :] + np.eye(d) * ~a[:, :, None]
        z = np.linalg.solve(t, a[:, :, None].astype(float))[..., 0]
        w[use] = z / z.sum(1, keepdims=True)
        drop = z < 0
        on[use] &= ~drop
        use = use[drop.any(1)]
        if not len(use):
            break

    def residual():
        grad = np.einsum("ijk,ik->ij", H, w)
        return grad.min(1) - (grad * w).sum(1)

    for j in np.flatnonzero(residual() < -1e-10):
        w[j] = ps.po.simplex(H[j])
    assert np.all(w >= -1e-12) and residual().min() >= -1e-9
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-12, rtol=0)
    return w


def coverage(tags, query, neighbors, other):
    count = np.column_stack(
        [np.bincount(t, minlength=int(t.max()) + 1)[q] for t, q in zip(tags, query, strict=True)]
    )
    fraction = (tags.shape[1] - count) / other
    assert np.all((fraction > 0) & (fraction < 1))
    eligible = tags[:, neighbors].transpose(1, 2, 0) != query.T[:, None, :]
    return eligible / fraction[:, None, :] - 1


def weights(folds, g, near, n):
    groups, first, inv = np.unique(g[:n], return_index=True, return_inverse=True)
    tags = folds[:, first]
    cv.equal(tags[:, inv], folds)
    G, idx = np.unique(g[n:], return_inverse=True)
    assert not np.intersect1d(groups, G).size
    simulated = tags[:, np.random.default_rng(SEED).integers(len(groups), size=len(G))][:, idx]
    global_w = ps.po.pooled(ps.po.gram(tags) + np.eye(len(tags)) / 12)
    d = len(tags)
    full = np.empty((len(g), len(NAMES), d))
    leave = np.zeros((n, d, d))
    errors = np.empty((len(g), len(NAMES)))
    for offset, query in [(0, folds), (n, simulated)]:
        for j in range(0, query.shape[1], 256):
            ix = offset + np.arange(j, min(j + 256, query.shape[1]))
            active = coverage(tags, query[:, ix - offset], inv[near[ix]], len(groups) - int(offset == 0))
            full[ix, 3] = global_w
            full[ix, 4] = 1 / d
            full[ix, 5] = np.eye(d)[-2]
            for arm, k in enumerate(K):
                A = active[:, :k]
                H = (A.swapaxes(1, 2) @ A) / k + np.eye(d) / 12
                w = minimize(H)
                full[ix, arm] = w
                if j == 0:
                    np.testing.assert_allclose(w[0], ps.po.simplex(H[0]), atol=1e-10, rtol=0)
                if arm == 0 and offset == 0:
                    for h in range(d):
                        keep = np.delete(np.arange(d), h)
                        leave[ix[:, None], h, keep] = minimize(H[:, keep][:, :, keep])
            errors[ix] = np.mean((active[:, : K[0]] @ full[ix].swapaxes(1, 2)) ** 2, axis=1)
    cv.equal(np.diagonal(leave, axis1=1, axis2=2), np.zeros((n, d)))
    audit = {}
    for label, s in [("development", slice(0, n)), ("simulated", slice(n, None))]:
        audit[label] = dict(
            n=len(full[s]),
            mean_weights=full[s, 0].mean(0).round(6).tolist(),
            global_weights=global_w.round(6).tolist(),
            mean_square_error=errors[s].mean(0).round(7).tolist(),
        )
    return full[:n], leave, audit


def run():
    args, cell, panels, folds, ref, sources, _ = fs.references()
    x, y, g, ids = args
    n = len(y)
    near = neighbors(x, g, cell, n)
    W, leave, audit = weights(folds, g, near, n)

    def apply(w):
        return np.einsum("ijk,ki->ji", w, ref)

    pred = apply(W)
    omitted = apply(leave)
    cv.equal(pred[-1], ref[-2])
    np.testing.assert_allclose(pred[-2], ref.mean(0), atol=1e-12)
    print(audit, flush=True)
    parts = [(ref[0], pred)]
    result = ps.evaluate(args, folds, ("aligned",), parts, NAMES)
    stats = {}
    ok = True
    for label, b in [("aligned", ref[0]), ("global", pred[3]), ("uniform", pred[4])]:
        sub = {}
        for name, unit in [("orders", g[:n]), ("blocks", (g[:n] - 1) // 128)]:
            out, passed = cv.up.sleep_propensity.assess(y, unit, [(b, pred[:1])], NAMES[:1])
            sub[name] = out[NAMES[0]]
            if label != "uniform":
                ok &= passed
        stats[label] = sub
    omit = {name: ps.po.paired(y, slice(None), ref[0], p) for name, p in zip(panels, omitted, strict=True)}
    ok &= all(min(v["net"], v["log_gain"]) > 0 for v in omit.values())

    def correct(p):
        return np.sum((p >= 0.5) == y, axis=-1).tolist()

    result.update(
        protocol=PROTOCOL,
        panels=panels,
        sources=sources,
        methods=NAMES,
        singles=correct(ref),
        correct=correct(pred),
        comparisons=stats,
        omitting_one=omit,
        roster=audit,
        simulation_seed=SEED,
        advance=bool(ok),
        coverage=fs.vt.coverage(args, folds[-2], ref, parts),
        regions={j: ps.po.paired(y, cell[:n] == j, ref[0], pred[0]) for j in range(6)},
        limits="OOF pool. Nearby order eligibility does not imply model support. Formal folds simulated with no labels or prediction export.",
    )
    print(correct(pred), result["coverage"], flush=True)
    (cv.REPORT / "nearby_rosters.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
