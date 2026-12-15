"""Audit a post-hoc payer-only pool on official training orders with a second optimizer."""

import json
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from threadpoolctl import threadpool_limits

from experiments.local_d15 import nearby_rosters as nr

ps, cv, fs = nr.ps, nr.cv, nr.fs
PROTOCOL = "4c6ee97e"
NAMES = nr.NAMES[:5]
SEED = 20270324


def verify(ids, g, cell, folds, near, W, ref):
    path = fs.rb.ev.ROOT / "data/official/train.csv"
    fees = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
    raw = pd.read_csv(path, usecols=["PassengerId", "Transported", *fees])
    n = len(raw)
    cv.equal(ids[:n], raw.PassengerId)
    group = raw.PassengerId.str[:4].astype(int).to_numpy()
    cv.equal(g[:n], group)
    groups, first, inv = np.unique(group, return_index=True, return_inverse=True)
    cv.equal(folds[:, first][:, inv], folds)
    pay = (raw[fees].fillna(0).to_numpy() > 0).any(1)
    cv.equal(pay, cell[:n] < 4)
    cv.equal(pay.sum(), 5040)
    # Reconstruct training sizes and membership using sets of original booking numbers.
    weights = np.zeros_like(W)
    active = np.flatnonzero(pay)
    A = np.empty((len(active), 64, len(folds)))
    for j, f in enumerate(folds):
        for k in np.unique(f):
            table = np.unique(group[f != k])
            q = np.flatnonzero(f[active] == k)
            assert not np.intersect1d(group[f == k], table).size
            present = np.isin(group[near[active[q], :64]], table)
            A[q, :, j] = ((len(groups) - 1) / len(table) * present - 1) / 8

    # NNLS minimizes w'Hw - 2 sum(w). Normalizing its nonnegative solution gives
    # the simplex optimum of w'Hw because nonzero entries have equal derivative.
    def solve(a):
        d = a.shape[2]
        reg = np.eye(d) / np.sqrt(12)
        b = np.r_[np.zeros(64), np.full(d, np.sqrt(12))]
        value = np.vstack([nnls(np.vstack([row, reg]), b)[0] for row in a])
        return value / value.sum(1, keepdims=True)

    weights[active] = solve(A)
    error = float(abs(weights[active] - W[active]).max())
    assert error < 1e-10
    keep = np.setdiff1d(np.arange(len(folds)), [1, 6, 7])
    outside = ref[7].copy()
    outside[active] = (solve(A[:, :, keep]) * ref[keep][:, active].T).sum(1)
    check = ref[0].copy()
    check[active] = (weights[active] * ref[:, active].T).sum(1)
    return pay, check, outside, error, raw.Transported.to_numpy(int), fs.rb.me.sha(path)


def selection(y, g, ref, pool, pay):
    hit = (ref >= 0.5) == y
    delta = ((pool >= 0.5) == y).astype(int) - hit.astype(int)
    masks = (pay, ~pay, np.ones_like(pay))
    z = np.stack([np.bincount(g, weights=m * delta) for m in masks], axis=1)
    z = z[np.any(z != 0, axis=1)]
    z /= np.maximum(1, np.linalg.norm(z, axis=0))
    score = z.sum(0)
    rng = np.random.default_rng(SEED)
    null = np.vstack([(2 * rng.integers(0, 2, (500, len(z)), dtype=np.int8) - 1) @ z for _ in range(40)])
    return dict(
        seed=SEED,
        standardized=score.round(6).tolist(),
        draws=len(null),
        marginal=float((1 + (null[:, 0] >= score[0] - 1e-10).sum()) / (len(null) + 1)),
        max_three=float((1 + (null.max(1) >= score[0] - 1e-10).sum()) / (len(null) + 1)),
    )


def run():
    args, cell, names, folds, ref, sources, _ = fs.references()
    x, y, g, ids = args
    n = len(y)
    near = nr.neighbors(x, g, cell, n)
    W, leave, _ = nr.weights(folds, g, near, n)
    pay, check, outside, error, truth, digest = verify(ids, g, cell, folds, near, W[:, 0], ref)
    cv.equal(truth, y)
    sources["official_training"] = digest
    pool = np.einsum("ijk,ki->ji", W[:, : len(NAMES)], ref)
    rest = np.einsum("ijk,ki->ji", leave, ref)
    parts = [(b, np.where(pay, pool, b)) for b in ref]
    np.testing.assert_allclose(check, parts[0][1][0], atol=1e-11, rtol=0)
    cv.equal(check >= 0.5, parts[0][1][0] >= 0.5)
    cv.equal(int(((check >= 0.5) == truth).sum()), 7538)
    result = ps.evaluate(args, folds, names, parts, NAMES)
    aligned = parts[0][1]
    by_start = {}
    ok = True
    for j, name in enumerate(names):
        b, p = parts[j]
        omitted = np.where(pay, rest[j], b)
        row = ps.po.paired(y, slice(None), b, p[0])
        single = ps.po.paired(y, slice(None), b, omitted)
        by_start[name] = dict(primary=row, omit=single)
        ok &= min(row["net"], row["log_gain"], single["net"], single["log_gain"]) > 0
    outside_stats = ps.po.paired(y, slice(None), ref[7], outside)
    ok &= min(outside_stats["net"], outside_stats["log_gain"]) > 0
    intervals = {}
    for j in (0, 7):
        intervals[names[j]] = {}
        for tag, group in (("orders", g[:n]), ("blocks", (g[:n] - 1) // 128)):
            v, passed = cv.up.sleep_propensity.assess(y, group, [parts[j]], NAMES)
            ok &= passed
            intervals[names[j]][tag] = v[NAMES[0]]
    losses = ((ref >= 0.5) != y).sum(0)
    buckets = {
        "never": losses == 0,
        "one": losses == 1,
        "repeated": (losses >= 2) & (losses < 9),
        "always": losses == 9,
    }
    counts = {
        name: dict(n=int(mask.sum()), **ps.po.paired(y, mask, ref[0], aligned[0]))
        for name, mask in buckets.items()
    }
    cv.equal(sum(c["net"] for c in counts.values()), 9)
    cv.equal(aligned[:, ~pay], np.broadcast_to(ref[0, ~pay], aligned[:, ~pay].shape))
    assert not counts["never"]["harmed"] and not counts["always"]["fixed"]
    result.update(
        protocol=PROTOCOL,
        sources=sources,
        panels=names,
        methods=NAMES,
        eligible=int(pay.sum()),
        max_weight_error=error,
        by_start=by_start,
        outside_nested=outside_stats,
        intervals=intervals,
        repeated=fs.ub.jc.repeated(y, g, parts),
        coverage=fs.vt.coverage(args, folds[-2], ref, parts),
        error_counts=counts,
        selection=selection(y, g[:n], ref[0], pool[0], pay),
        advance=bool(ok),
        limits="Post-hoc payer group. Every constituent predictor excluded the queried booking. All starting points share the same pooled payer prediction; the selection check covers only three possible scopes.",
    )
    print(by_start["aligned"], outside_stats, result["selection"], counts, flush=True)
    (cv.REPORT / "payer_pool.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
