"""Reduce reliance on a region when it excludes the query's nearest training examples."""

import json
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit, logit
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from experiments.causilo_cluster_context_d02.geometry import distances, manifest_coordinates
from experiments.local_d15.contributions import cv, ba

NAMES = ("nearest32", "nearest8", "nearest128", "fold_mean", "inside", "reverse")


def retention(x, f, expected):
    def centers(t, seed):
        z = manifest_coordinates(x, t)
        model = KMeans(n_clusters=6, n_init=10, random_state=seed, algorithm="lloyd").fit(z[t])
        return model.transform(z), model.predict(z)

    def support(t, q, geometry):
        d, route = geometry
        nearest = t[np.argsort(d[t], axis=0, kind="stable")[:2048]]
        return nearest.T, route[q]

    def common(a, b):
        s, i = a
        t, j = b
        return np.array([[len(np.intersect1d(u, v)) for v in t] for u in s])[i, j]

    fixed = centers(np.arange(len(x)), 441)
    result = np.zeros((3, len(f)), int)
    for k in range(6):
        t, q = np.flatnonzero(f != k), np.flatnonzero(f == k)
        old = np.flatnonzero(f % 3 != k % 3)
        model = support(t, q, centers(t, 441))
        result[0, q] = common(support(old, q, centers(old, 441)), model)
        result[1, q] = common(support(t, q, centers(t, 17771)), model)
        result[2, q] = common(support(old, q, fixed), support(t, q, fixed))
    cv.equal(result[0], expected)
    return {
        name: dict(mean=round(float(v.mean()), 3), minimum=int(v.min()), under_half=int((v < 1024).sum()))
        for name, v in zip(("nested", "other_seed", "fixed_centers"), result, strict=True)
    }


def overlap(x, g, t, q):
    assert "Transported" not in x and not np.intersect1d(g[t], g[q]).size
    distance, route, radius = distances(x, t, q, query_radius=True)
    coords = manifest_coordinates(x, t)
    nearest = np.argsort(distance, axis=0, kind="stable")[:2048]
    pool = np.zeros_like(distance, bool)
    pool[nearest, np.arange(6)] = True
    edge = distance[nearest[-1], np.arange(6)]
    inside = radius <= edge[route]
    hits = []
    for i in range(0, len(q), 128):
        d = cdist(coords[q[i : i + 128]], coords[t], "sqeuclidean")
        rows = np.argsort(d, axis=1, kind="stable")[:, :128]
        hits.append(pool[rows, route[i : i + 128, None]])
    hits = np.vstack(hits)
    cov = np.stack([hits[:, :k].mean(1) for k in (32, 8, 128)])
    return np.vstack([cov, np.full(len(q), cov[0].mean()), inside, 2 - cov[0]])


def panel(x, y, g, cell, f, ref, base, food, fixed):
    n = len(y)
    coverage = np.full((len(NAMES), n), np.nan)
    for k in np.unique(f):
        t, q = np.flatnonzero(f != k), np.flatnonzero(f == k)
        coverage[:, q] = overlap(x, g, t, q)
    assert np.isfinite(coverage).all()
    paid = cell[:n] < 2
    ranked, global_p, regional = (ref[s] for s in ("ranked", "global_pair", "regional"))
    # Keep the 50% Earth-payer component exactly as fitted.
    shift = (coverage - 1) * 0.5 * (regional - global_p) * np.where(paid, 0.5, 1.0)
    before = ranked
    after = ranked + shift
    assert np.all((after > 0) & (after < 1))
    active = (base >= 0.5) & (food < 0.5)
    np.testing.assert_allclose(base[~active], food[~active], atol=1e-10, rtol=0)
    mask = active | fixed
    change = logit(after) - logit(before)
    proposal = np.where(mask, base, expit(logit(base) + change))
    proposal = np.where(shift == 0, base, proposal)
    assert np.all((proposal > 0) & (proposal < 1))
    cv.equal(proposal[:, mask], np.tile(base[mask], (len(NAMES), 1)))
    info = dict(
        mean=float(coverage[0].mean().round(5)),
        all_32=int((coverage[0] == 1).sum()),
        none=int((coverage[0] == 0).sum()),
        less_than_half=int((coverage[0] < 0.5).sum()),
        outside=int((coverage[4] == 0).sum()),
        preserved=int(mask.sum()),
    )
    return (before, after), (base, proposal), info


def assess(y, g, results):
    a, b, info = zip(*results, strict=True)
    raw, _ = cv.up.sleep_propensity.assess(y, g, a, NAMES)
    stack, ok = cv.up.sleep_propensity.assess(y, g, b, NAMES)
    better = all(stack["nearest32"][key][0] > stack["fold_mean"][key][0] for key in ("net", "log_gain"))
    return dict(coverage=info, ranked=raw, full=stack, advance=bool(ok and better))


def run():
    x, y, g, ids, base = cv.at.inputs()
    n = len(y)
    cell = cv.at.profiles(x, g)[0]
    fixed = (ba.cryosleep.groups(x, g)[0] | ba.europa_position.design(x, g)[1])[:n]
    panels = []
    for key, p in zip(cv.up.PANELS, base, strict=True):
        f, food, ref = cv.up.late_transfer.inputs(key, ids, g, n)
        result = panel(x, y, g, cell, f, ref, p, food, fixed)
        panels.append(result)
        print(key, result[-1], flush=True)
    initial = assess(y, g, panels)
    path = cv.OUT / "replay.npz"
    assert cv.b.sha256(path) == json.loads((cv.REPORT / "sixfold.json").read_text())["sha256"]
    with np.load(path) as z:
        f = cv.folds(g, n)
        cv.equal(z["ids"], ids[:n])
        cv.equal(z["fold"], f)
        supports = retention(x, f, z["retained"])
        ref = dict(ranked=z["ranked"], global_pair=z["global_pair"], regional=z["bases"][1, 1])
        six = panel(x, y, g, cell, f, ref, z["upward_prices"], z["food_density"], fixed)
    later = assess(y, g, [six])
    report = dict(
        protocol="085b0468",
        panels=cv.up.PANELS,
        order=("mean", "lower", "upper"),
        support_intersections=supports,
        previous=initial,
        sixfold=later,
        limits="Reused development outcomes. Weights use only the query and current training fold covariates. Order bootstrap conditions on the existing predictions.",
    )
    (cv.REPORT / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
