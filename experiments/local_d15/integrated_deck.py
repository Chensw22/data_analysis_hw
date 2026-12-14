"""Use a passenger's integrated deck likelihood in the two-state bill mixture."""

import json
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import rounded_rank as rr, restored_neighbors as rn, partial_charge as pc
from experiments.local_d15.linear_location import cv

NAMES = ("own17", "own33", "median")


def integrate(L, sd, y, weight, cfg):
    # Use the same track calibration as the point estimate, removing only the
    # passenger's emission before averaging the two conditional likelihoods.
    prior = np.bincount(y) / len(y)
    obs = (1 - cfg["error"]) * np.eye(3)[y] + cfg["error"] * prior[y, None]
    ordered = np.argsort(L)
    a, b = hermgauss(17)
    c, d = hermgauss(33)
    nodes = np.r_[a, c, a] * np.sqrt(2.0)
    mass = np.zeros((4, len(nodes)))
    mass[0, 8] = 1
    mass[1, :17] = mass[3, -17:] = b / b.sum()
    mass[2, 17:50] = d / d.sum()
    out = np.empty((4, len(L)))
    typical = np.median(sd)
    for i in range(len(L)):
        t = ordered[ordered != i]
        ask = L[i] + nodes * sd[i]
        ask[-17:] = L[i] + nodes[-17:] * typical
        low, high = rr.tracks(L[t], ask, weight[t], obs[t], prior, cfg)
        a0 = (mass @ (low @ obs[i])) * (1 - weight[i])
        a1 = (mass @ (high @ obs[i])) * weight[i]
        out[:, i] = a1 / (a0 + a1)
    return out


def columns(x, g, pay, arrays):
    A, B, R, S, Z, V = arrays
    prior = expit(Z[:, -2] / 0.3)
    cfgs = json.loads((rr.dp.REPORT / "deck_calibration.json").read_text())["settings"]
    columns = np.full((len(NAMES), len(pay)), np.nan)
    totals = {}
    for h, idx, groups, _, L, sd, u, r, y in rr.visible():
        j = np.searchsorted(pay, idx)
        cv.equal(pay[j], idx)
        cv.equal(g[idx], groups)
        cv.equal(np.unique(x.Deck.iloc[idx].to_numpy(), return_inverse=True)[1], y)
        cfg = cfgs[h]
        w = expit(u + cfg["bias"] + cfg["scale"] * r)
        np.testing.assert_allclose(w.clip(1e-6, 1 - 1e-6), prior[j], rtol=0, atol=1e-11)
        post = integrate(L, sd, y, w, cfg)
        p = post.clip(1e-6, 1 - 1e-6)
        np.testing.assert_allclose(p[0], expit(V[j]), rtol=0, atol=1e-10)
        columns[:, j] = logit(p[1:])
        diff = abs(post[1:] - post[0])
        totals[rr.dp.ps.ap.HOME[h]] = dict(
            n=len(j),
            point_check=float(abs(p[0] - expit(V[j])).max()),
            mae=diff.mean(1).round(6).tolist(),
            over_01=(diff > 0.1).sum(1).tolist(),
            mean_abs_17_33=round(float(abs(post[1] - post[2]).mean()), 7),
        )
        print(h, totals[rr.dp.ps.ap.HOME[h]], flush=True)
    assert np.isfinite(columns).all()
    options = [arrays]
    for v in columns:
        fields = Z.copy()
        fields[:, -1] = 0.3 * v - Z[:, -2]
        options.append((A, B, R, S, fields, v))
    return options, totals


def forecasts(x, y, g, ids, base, pay, options):
    data, bank, rows, service = pc.inputs(x, g)
    cv.equal(pay, bank)
    rows = rows[rows < len(y)]
    partial = pc.partial_design(x, g, data, pay, rows, service)
    assert all(np.all(w[0].sum(1) > 0) for _, _, w, _, _ in partial[-1])
    full = np.flatnonzero(pay < len(y))
    i = np.r_[pay[full], rows]
    assert len(i) == len(np.unique(i)) == 3568
    blank = np.array([], int)
    panels = []
    for name, f, p in rn.panels(y, g, ids, base):
        pred = np.full((len(options), len(i)), np.nan)
        for k in np.unique(f):
            t = full[f[pay[full]] != k]
            q = full[f[pay[full]] == k]
            ask = f[rows] == k
            assert not np.intersect1d(g[pay[t]], g[i[f[i] == k]]).size
            for j, arrays in enumerate(options):
                param = pc.lin.coefficients(t, blank, arrays, y[pay[t]], blank, "separate")
                known, extra = pc.predict(param, arrays, q, partial, ask, p[rows])
                pred[j, q] = known
                pred[j, len(full) + np.flatnonzero(ask)] = extra[0]
        assert ((pred >= 0) & (pred <= 1)).all()
        panels.append(pred)
        print("bills", name, flush=True)
    return i, panels


def run():
    x, y, g, ids, base = cv.at.inputs()
    pay, _, arrays = pc.lin.design(x, g, ids)
    options, checks = columns(x, g, pay, arrays)
    i, bills = forecasts(x, y, g, ids, base, pay, options)
    parts, details = rn.forecasts(x, y, g, ids, base)
    old = json.loads((cv.REPORT / "combined_neighbors.json").read_text())
    cv.equal(list(details["totals"]), old["panels"])
    stats = {}
    for j, tag in enumerate(("bills", "combined")):
        compared = []
        correct = []
        for ix, ((p, neighbors), alt) in enumerate(zip(parts, bills, strict=True)):
            prior = neighbors[0] if j else p
            z = np.tile(prior, (len(options), 1))
            z[:, i] = 0.75 * prior[i] + 0.25 * alt
            correct.append(((z >= 0.5) == y).sum(1).tolist())
            assert correct[-1][0] == old["correct"][1 + 2 * j][ix]
            compared.append((z[0], z[1:]))
        score = cv.up.sleep_propensity.assess
        prev, good = score(y, g, compared[:-1], NAMES)
        last, _ = score(y, g, compared[-1:], NAMES)
        passed = good and all(last["own17"][k][0] > 0 for k in ("net", "log_gain"))
        stable = all(
            np.sign(data["own17"][k][0]) == np.sign(data["own33"][k][0])
            for k in ("net", "log_gain")
            for data in (prev, last)
        )
        stats[tag] = dict(previous=prev, sixfold=last, correct=correct, advance=bool(passed and stable))
        print(tag, correct, stats[tag]["advance"], flush=True)
    result = dict(
        protocol="3307f2ad",
        panels=old["panels"],
        methods=["fixed", *NAMES],
        posteriors=checks,
        performance=stats,
        order=["mean", "lower", "upper"],
        advance=stats["combined"]["advance"],
        limits="Only the focal passenger's amount varies. Anchors and deck parameters are fixed. Repeated development splits share labels.",
    )
    (cv.REPORT / "integrated_deck.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
