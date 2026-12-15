"""Refit the two-state bill model under orthonormal constraints on the service slopes."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.local_d15.full_roster import cv, lin, pc, sc, ss, tw

PROTOCOL = "efafe395"
NAMES = ("pairwise", "fixed_ratio")
EMPTY = np.array([], dtype=int)


def bases():
    # Keep the sign bounds of lin.coefficients in positions 0, 1, and 3.
    pairs = np.zeros((5, 5))
    pairs[0, 0] = 1
    pairs[1:3, 1] = pairs[3:, 3] = 1 / np.sqrt(2)
    single = np.zeros_like(pairs)
    direction = np.array([5, -2, -2, 10, 10])
    single[:, 0] = direction / np.linalg.norm(direction)
    return (np.eye(5), pairs, single)


def fit(arrays, t, labels, projection):
    a = arrays[0]
    design = np.c_[a[:, :-5], a[:, -5:] @ projection]
    # Transform the original starting slopes too, so unused directions stay exactly zero.
    start = np.zeros(a.shape[1])
    start[0] = -0.5
    start[-5:] = projection.T @ np.array([-0.6, 0.25, 0.25, -1, -1])
    initial = (start, np.zeros(arrays[2].shape[1]), np.zeros(arrays[4].shape[1]), np.ones(1))
    b, d, e, h = lin.coefficients(t, EMPTY, (design, *arrays[1:]), labels, EMPTY, "separate", initial=initial)
    unused = (projection == 0).all(0)
    assert (b[-5:][unused] == 0).all()
    # Prediction and integration both use original amounts and the implied five slopes.
    mapped = np.r_[b[:-5], projection @ b[-5:]]
    np.testing.assert_allclose(design @ b, a @ mapped, rtol=0, atol=1e-11)
    np.testing.assert_allclose(b @ b, mapped @ mapped, rtol=0, atol=1e-12)
    assert (mapped[-5:] * np.array([-1, 1, 1, -1, -1]) >= 0).all()
    return mapped, d, e, h


def panel(args, material, f, ref):
    x, y, g, ids = args
    pay, arrays, rows, partial = material
    n = len(y)
    full = np.flatnonzero(pay < n)
    count = int(f.max()) + 1
    if count == 6:
        shift, bill = ss.extras(*args, f)
        with np.load(cv.OUT / "replay.npz") as z:
            origin = ss.assemble(z, z["bases"][1], z["price"][1], shift, bill)[2]
    else:
        with np.load(tw.OUT / "replay.npz") as z:
            origin, bill = z["neighbors"], z["bill_estimate"]
    pred = np.full((3, n), np.nan)
    slopes = np.zeros((count, 3, 5))
    for k in range(count):
        t = full[f[pay[full]] != k]
        q = full[f[pay[full]] == k]
        ask = f[rows] == k
        assert not np.intersect1d(g[pay[t]], g[:n][f == k]).size
        for j, projection in enumerate(bases()):
            pars = fit(arrays, t, y[pay[t]], projection)
            slopes[k, j] = pars[0][-5:] * 3
            known, extra = pc.predict(pars, arrays, q, partial, ask, np.full(len(rows), np.nan))
            pred[j, pay[q]] = known
            pred[j, rows[ask]] = extra[0]
    np.testing.assert_allclose(pred[0], bill, rtol=0, atol=1e-10, equal_nan=True)
    i = np.sort(np.r_[pay[full], rows])
    cv.equal(np.flatnonzero(np.isfinite(pred).all(0)), i)
    out = np.tile(origin, (3, 1))
    out[:, i] = 0.75 * origin[i] + 0.25 * pred[:, i]
    np.testing.assert_allclose(out[0], ref, rtol=0, atol=1e-10)
    cv.equal(out[0] >= 0.5, ref >= 0.5)
    print(count, ((out >= 0.5) == y).sum(1), flush=True)
    return (ref, out[1:]), (pred[0, i], pred[1:, i]), slopes.mean(0).round(6).tolist()


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    n = len(y)
    f, final, _, hashes = sc.inputs(y, g, ids)
    pay, _, arrays = lin.design(x, g, ids)
    data, bank, rows, service = pc.inputs(x, g)
    rows = rows[rows < n]
    cv.equal(pay, bank)
    assert (pay < n).sum() == 3200 and len(rows) == 368
    partial = pc.partial_design(x, g, data, pay, rows, service)
    material = pay, arrays, rows, partial
    i = np.sort(np.r_[pay[pay < n], rows])
    panels, bills, slopes = [], [], {}
    for m, ref in zip((6, 12), final[1:], strict=True):
        a, b, slopes[m] = panel(args, material, f % m, ref)
        panels.append(a)
        bills.append(b)
    stats, ok = cv.up.sleep_propensity.assess(y, g, panels, NAMES)
    native, _ = cv.up.sleep_propensity.assess(y[i], g[i], bills, NAMES)
    for j, name in enumerate(NAMES):
        s = stats[name]
        gain = np.stack([((p[j] >= 0.5) == y).astype(int) - ((ref >= 0.5) == y) for ref, p in panels])
        s["net_by_split"] = gain.sum(1).tolist()
        s["partial_net"] = gain[:, rows].sum(1).tolist()
        s["common_fixed"] = int((gain > 0).all(0).sum())
        s["common_harmed"] = int((gain < 0).all(0).sum())
    s, base = stats[NAMES[0]], native[NAMES[0]]
    passed = bool(
        ok
        and min(s["net_by_split"]) > 0
        and min(s["by_split_log_gain"]) > 0
        and base["net"][0] > 0
        and base["log_gain"][0] > 0
    )
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        slope_order=("original", *NAMES),
        mean_per_1000=slopes,
        native=native,
        results=stats,
        advance=passed,
        limits="The slope constraints follow earlier development fits. Both booking splits reuse the same outcomes.",
    )
    (cv.REPORT / "shared_slopes.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
