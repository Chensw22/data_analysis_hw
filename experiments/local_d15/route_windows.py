"""Test signed and symmetric windows of visible registration records from other bookings."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import cabin_transfer as ct, state_services as ss
from experiments.local_d15.full_roster import cv, sc, rn

PROTOCOL = "af775689"
BORDERS = (0, 1, 4, 8, 16, 32, 64)
NAMES = ("reselect", "cancri", "reverse", "distance_1", "distance_2_4", "distance_9_16")
FEATURES = (
    "cancri",
    "trappist",
    "pso",
    "asleep",
    "child",
    "young",
    "older",
    "solo",
    "earth",
    "mars",
    "europa",
    "zero",
    "earth_zero",
    "earth_paid",
    "size",
    "log_total",
    "personal",
    "food_shop",
    "multiple",
)
SEED = 325150


def matrix(x, g, target):
    assert "Transported" not in x

    def flag(field, level):
        return x[field].eq(level).fillna(False).to_numpy(float)

    fee = x[ss.ap.FEES].fillna(0).to_numpy(float)
    total = fee.sum(1)
    size = np.bincount(g)[g]
    a = x.Age.to_numpy(float)
    earth = flag("HomePlanet", "Earth")
    raw = np.column_stack(
        [
            *(flag("Destination", name) for name in ("55 Cancri e", "TRAPPIST-1e", "PSO J318.5-22")),
            flag("CryoSleep", "True"),
            a < 13,
            (a >= 13) & (a < 25),
            a >= 45,
            size == 1,
            earth,
            flag("HomePlanet", "Mars"),
            flag("HomePlanet", "Europa"),
            total == 0,
            target,
            earth * (total > 0),
            size,
            np.log1p(total),
            fee[:, [0, 3, 4]].sum(1) > 0,
            fee[:, 1:3].sum(1) > 0,
            (fee > 0).sum(1) >= 2,
        ]
    )
    groups = np.unique(g)
    cv.equal(groups, np.arange(1, g.max() + 1))
    z = np.zeros((len(groups), len(FEATURES)))
    np.add.at(z, g - 1, raw / size[:, None])
    sums = np.vstack([np.zeros(len(FEATURES)), np.cumsum(z, axis=0)])

    def part(i):
        return sums[np.clip(i, 0, len(groups))]

    names = []
    design = []
    for lo, hi in zip(BORDERS[:-1], BORDERS[1:], strict=True):
        before = (part(groups - 1 - lo) - part(groups - 1 - hi)) / (hi - lo)
        after = (part(groups + hi) - part(groups + lo)) / (hi - lo)
        for key, col in (("diff", after - before), ("sum", after + before)):
            design.append(col)
            names.extend(f"{v}_{key}_{lo + 1}_{hi}" for v in FEATURES)
    D = np.column_stack(design)
    assert D.shape == (len(groups), 228) and np.isfinite(D).all()
    focus = [names.index(f"cancri_diff_{k}") for k in ("5_8", "1_1", "2_4", "9_16")]
    check = np.zeros(len(groups))
    for j in range(5, 9):
        check[:-j] += z[j:, 0] / 4
        check[j:] -= z[:-j, 0] / 4
    np.testing.assert_allclose(check, D[:, focus[0]], atol=1e-11, rtol=0)
    return D[g - 1], names, focus


def pick(a, b, labels, teacher, names, focus):
    mean = a.mean(0)
    std = a.std(0)
    assert std.min() > 0
    t = (a - mean) / std
    d = t.T @ (labels - teacher)
    h = 16 + (t * t).T @ (teacher * (1 - teacher))
    score = d * d / h
    j = int(np.argmax(score))
    rows = np.array([j, focus[0], *focus])
    mult = d[rows] / h[rows]
    mult[2] *= -1
    shift = mult[:, None] * ((b[:, rows] - mean[rows]) / std[rows]).T
    cv.equal(shift[1], -shift[2])
    return shift, dict(
        winner=names[j],
        selected=float(mult[0]),
        fixed=float(mult[1]),
        fixed_rank=int(1 + (score > score[focus[0]]).sum()),
    )


def panel(x, y, g, ids, active, tab, names, focus, fold, p):
    out = np.zeros((len(NAMES), len(y)))
    fits = []
    for k, (t, q, prob) in enumerate(rn.signed_tariff.teachers("new", x, y, g, ids, fold)):
        cv.equal(t, np.flatnonzero(fold != k))
        cv.equal(q, np.flatnonzero(fold == k))
        assert not np.intersect1d(g[t], g[q]).size
        a = t[active[t]]
        b = q[active[q]]
        out[:, b], fit = pick(tab[a], tab[b], y[a], prob[active[t]], names, focus)
        fits.append(fit)
    result = np.where(out == 0, p, expit(logit(p) + out))
    cv.equal(result[:, ~active[: len(y)]], np.tile(p[~active[: len(y)]], (len(NAMES), 1)))
    print(len(fits), ((result >= 0.5) == y).sum(1), flush=True)
    return (p, result), fits


def signs(X, residual, unit, rng, j):
    _, loc = np.unique(unit, return_inverse=True)
    agg = np.zeros((loc.max() + 1, X.shape[1]))
    np.add.at(agg, loc, (X - X.mean(0)) * residual[:, None])
    norm = agg / np.linalg.norm(agg, axis=0)
    score = norm.sum(0)
    hit = 0
    for start in range(0, 4999, 100):
        flip = rng.choice([-1.0, 1.0], size=(min(100, 4999 - start), len(norm)))
        hit += int((np.abs(flip @ norm).max(1) >= abs(score[j]) - 1e-12).sum())
    return dict(
        units=len(agg),
        z=float(score[j]),
        abs_rank=int(1 + (abs(score) > abs(score[j])).sum()),
        tail=(1 + hit) / 5000,
    )


def run():
    x, y, g, ids = cv.b.load_manifest()
    n = len(y)
    cell = cv.at.profiles(x, g)[0]
    active = cell == 4
    D, names, focus = matrix(x, g, active)
    f, final, _, hashes = sc.inputs(y, g, ids)
    pairs, models = [], {}
    for count, p in zip((6, 12), final[1:], strict=True):
        pair, models[count] = panel(x, y, g, ids, active, D, names, focus, f % count, p)
        pairs.append(pair)
    stats, ok = ct.summarize(y, g, final, pairs, cell[:n] < 4, NAMES)
    i = np.flatnonzero(active[:n])
    r = y[i] - final[1:, i].mean(0)
    mod = ss.unanimous(y, g, ids, f, pairs, i, expected=299, names=NAMES)
    rng = np.random.default_rng(SEED)
    j = focus[0]
    test = D[n:, j][active[n:]]
    info = {}
    for name, z in [("early", D[i, j] < -0.001), ("late", D[i, j] > 0.001)]:
        info[name] = dict(n=int(z.sum()), observed=float(y[i][z].mean()), residual=float(r[z].mean()))
    perm = {k: signs(D[i], r, u, rng, j) for k, u in [("order", g[i]), ("block", (g[i] - 1) // 128)]}
    primary = mod["reselect"]
    passed = ok and min(np.subtract(primary["repaired"], primary["broken"])) > 0
    record = dict(
        protocol=PROTOCOL,
        seed=SEED,
        draws=4999,
        sources=hashes,
        columns=FEATURES,
        window_edges=BORDERS,
        screened=len(names),
        panels=[6, 12],
        train=int(len(i)),
        test=int(len(test)),
        mean_by_set=[float(D[i, j].mean()), float(test.mean())],
        discovery=info,
        selection=perm,
        models=models,
        results=stats,
        unanimous=mod,
        advance=bool(passed),
        limits="All data are development data. The fixed window was noticed after a search. Re-selection uses only training-booking labels, but this family was suggested by prior comparisons. The sign check is conditional on fixed residuals.",
    )
    (cv.REPORT / "route_windows.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(info, perm, passed, flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
