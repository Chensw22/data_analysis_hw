"""Pool eight out-of-booking predictions using only overlaps of available training orders."""

from itertools import combinations
import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15.full_roster import cv, sc, tw
from experiments.local_d15.inner_size import paired

PROTOCOL = "c88ee064"
METHODS = ("overlap", "uniform", "unregularized", "count", "omit_aligned")


def load():
    x, y, g, ids = cv.b.load_manifest()
    f, final, _, sha = sc.inputs(y, g, ids)
    old = json.loads((cv.REPORT / "combined_neighbors.json").read_text())
    names = (*cv.up.PANELS, "sixfold", "twelvefold")
    cv.equal(names[:-1], old["panels"])
    n = len(y)
    tags = [cv.up.late_transfer.inputs(name, ids, g, n)[0] for name in cv.up.PANELS]
    folds = np.stack([*tags, f % 6, f])
    groups, idx, inv = np.unique(g[:n], return_index=True, return_inverse=True)
    assert len(groups) == 6217 and not np.intersect1d(groups, g[n:]).size
    cv.equal(folds[:, idx][:, inv], folds)
    with np.load(tw.OUT / "replay.npz") as z:
        preds = np.vstack([z["previous"], z["combined"]])
    cv.equal(((preds[:-1] >= 0.5) == y).sum(1), old["correct"][-1])
    cv.equal(preds[[1, 6, 7]], final)
    assert ((preds > 0) & (preds < 1)).all()
    return y, g[:n], preds, names, folds[:, idx], sha


def gram(folds):
    m, n = folds.shape
    D = np.zeros((m, m))
    for j, a in enumerate(folds):
        ca = np.bincount(a)[a]
        for k, b in enumerate(folds[: j + 1]):
            cb = np.bincount(b)[b]
            both = np.bincount(a * (b.max() + 1) + b)[a * (b.max() + 1) + b]
            shared = n - ca - cb + both
            D[j, k] = D[k, j] = np.mean((n - 1) * shared / ((n - ca) * (n - cb)) - 1)
    assert np.linalg.eigvalsh(D).min() > 0
    return D


def simplex(D):
    m = len(D)
    best = np.inf
    result = None
    for count in range(1, m + 1):
        for s in combinations(range(m), count):
            z = np.linalg.solve(D[np.ix_(s, s)], np.ones(count))
            if z.min() <= 0:
                continue
            w = np.zeros(m)
            w[list(s)] = z / z.sum()
            v = w @ D @ w
            if v < best:
                best = v
                result = w
    assert np.min(D @ result - best) > -1.0e-10
    return result


def pooled(H, skip=None):
    keep = np.arange(len(H)) != skip if skip is not None else np.ones(len(H), bool)
    w = np.zeros(len(H))
    w[keep] = simplex(H[np.ix_(keep, keep)])
    return w


def run():
    y, g, p, names, folds, sha = load()
    D = gram(folds)
    H = D + np.eye(len(D)) / 12
    leave = np.stack([pooled(H, j) for j in range(len(D))])
    counts = np.array([len(np.unique(a)) for a in folds])
    z = counts - 1
    w = np.stack([pooled(H), np.full(len(D), 1 / len(D)), pooled(D), z / z.sum(), leave[0]])
    np.testing.assert_allclose(w.sum(1), 1.0, atol=1e-13, rtol=0)
    assert w.min() >= 0
    probs = w @ p
    baseline = p[-2:].mean(0)
    correct = ((probs >= 0.5) == y).sum(1)
    print(w.round(4), correct, flush=True)
    stats = {}
    ok = True
    for name, ref in (("six_twelve", baseline), ("aligned", p[0])):
        result = {}
        for tag, groups in (("orders", g), ("blocks", (g - 1) // 128)):
            result[tag], good = cv.up.sleep_propensity.assess(y, groups, [(ref, probs)], METHODS)
            ok &= good
        stats[name] = result
    omission = {name: paired(y, slice(None), baseline, a) for name, a in zip(names, leave @ p, strict=True)}
    ok &= all(min(v["net"], v["log_gain"]) > 0 for v in omission.values())
    report = dict(
        protocol=PROTOCOL,
        sources=sha,
        panels=names,
        n_orders=folds.shape[1],
        counts=counts.tolist(),
        singles=((p >= 0.5) == y).sum(1).tolist(),
        gram=D.round(8).tolist(),
        methods=METHODS,
        weights=w.round(8).tolist(),
        correct=correct.tolist(),
        by_reference=stats,
        omitting_one=omission,
        advance=bool(ok),
        limits="Repeated development data. Overlaps measure available training bookings, not the retained local support or independent predictions. No evaluation labels determine the weights.",
    )
    (cv.REPORT / "panel_overlap.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
