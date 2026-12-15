"""Measure a shared F/G fore-section contrast beyond the existing starboard peak."""

import json

import numpy as np
from scipy.special import ndtri, ndtr
from threadpoolctl import threadpool_limits
from experiments.local_d15 import regional_floor as rf, vertical_transfer as vt

ps, cv, rb, ub = rf.ps, rf.cv, rf.rb, rf.ub
PROTOCOL = "ba0b3ab2"
NAMES = ("half", "full", "nonpayer", "paid", "other_deck", "port", "reflected")
FITS = ("joint", "F", "G", "port", "reflected")


def references():
    args, panels, folds, old, _, _, sources = ps.references()
    x, y, g, ids = args
    n = len(y)
    cell = cv.at.profiles(x, g)[0]
    sources["endpoints"] = rb.report("upper_bound")["sha256"]
    assert sources["endpoints"] == rb.me.sha(ub.CACHE)
    with np.load(ub.CACHE) as data:
        z = dict(data)
    cv.equal(z["ids"], ids)
    cv.equal(z["folds"], folds)
    cv.equal(z["panels"][0], old)
    ref = rf.updated(z["panels"], z["dev"], z["paid"], cell[:n])[2][1]
    cv.equal(((ref >= 0.5) == y).sum(1), [7529, 7465, 7498, 7506, 7462, 7460, 7512, 7512, 7503])
    return args, cell, panels, folds, ref, sources, z


def positions(x):
    assert "Transported" not in x
    side = x.Side.fillna("?").to_numpy()
    deck = x.Deck.fillna("?").to_numpy()
    num = x.CabinNumber.fillna(-1).to_numpy(float)
    outputs = np.zeros((len(FITS), len(x)))

    def gaussian(center):
        return np.exp(-0.5 * ((num - center) / 150) ** 2)

    weight = 1 - gaussian(950)
    for j, name in enumerate(FITS):
        for layer in ("F", "G"):
            if name in ("F", "G") and name != layer:
                continue
            mask = (side == ("P" if name == "port" else "S")) & (deck == layer)
            assert np.all(num[mask] >= 0)
            a = gaussian(320)
            if name == "reflected":
                a += gaussian(1580)
            center = np.average(a[mask], weights=weight[mask])
            outputs[j, mask] = 0.35 * weight[mask] * (a[mask] - center)
            np.testing.assert_allclose(outputs[j, mask].sum(), 0, atol=1e-11)
    cv.equal(outputs[0], outputs[1] + outputs[2])
    return deck, outputs


def designs(args):
    x, _, g, ids = args
    pay, zero, original = ps.lin.design(x, g, ids)
    A, B, R, S, Z, V = ps.rw.variants(x, g, pay, original)[0][1]
    deck, fields = positions(x)
    data = [(A, B, np.c_[R, m[pay]], np.c_[S, m[zero]], Z, V) for m in fields]
    return pay, zero, data, deck, fields


def gradient(data, t, v, label, other):
    A, B, R, S, Z, V = data
    cuts = np.cumsum([a.shape[1] for a in (A, B, R, Z)])
    train = A[t], B[v], R[t], S[v], Z[t], V[t]
    d = np.zeros(cuts[-1] + 1)
    d[[0, cuts[0], cuts[2] - 1, -1]] = [-0.5, 0.1, -0.4, 0.6]
    direction = np.zeros_like(d)
    direction[cuts[2] - 1] = 1

    def cost(b):
        return ps.lin.loss(b, cuts, train, label, other, "shared")

    check = (cost(d + 1e-5 * direction)[0] - cost(d - 1e-5 * direction)[0]) / 2e-5
    np.testing.assert_allclose(check, cost(d)[1] @ direction, atol=1e-6, rtol=1e-7)


def predict(y, g, cell, design, plans, ref, check=False):
    pay, zero, arrays, deck, fields = design
    out = np.full((len(NAMES), len(ref)), np.nan)
    coef = []
    for train, q in plans:
        assert train.max() < len(y) and not np.intersect1d(g[train], g[q]).size
        assert np.isnan(out[:, q]).all()
        t = np.flatnonzero(np.isin(pay, train))
        v = np.flatnonzero(np.isin(zero, train))
        a, b = y[pay[t]], y[zero[v]]
        if check:
            gradient(arrays[0], t, v, a, b)
            check = False
        beta = np.array([ps.lin.coefficients(t, v, m, a, b, "shared")[1][-1] for m in arrays])
        coef.append(beta.round(6).tolist())
        delta = 0.5 * beta[0] * fields[0, q]
        cross = 0.5 * np.where(deck[q] == "F", beta[2], beta[1]) * fields[0, q]
        effects = np.vstack(
            [
                delta,
                2 * delta,
                delta * (cell[q] >= 4),
                delta * (cell[q] < 4),
                cross,
                0.5 * beta[3] * fields[3, q],
                0.5 * beta[4] * fields[4, q],
            ]
        )
        out[:, q] = np.where(effects == 0, ref[q], ndtr(ndtri(ref[q]) + effects).clip(1e-12, 1 - 1e-12))
    assert ((out > 0) & (out < 1)).all()
    cv.equal(out[0], np.where(cell[: len(ref)] < 4, out[3], out[2]))
    return out, coef


def compare(y, mask, parts):
    rows = [ps.po.paired(y, mask, r, p[0]) for r, p in parts]
    return {key: [s[key] for s in rows] for key in rows[0]}


def run():
    args, cell, panels, folds, ref, sources, _ = references()
    x, y, g, ids = args
    n = len(y)
    design = designs(args)
    deck = design[3][:n]
    side = x.Side.fillna("?").to_numpy()[:n]
    parts = []
    coef = {}
    for name, f, r in zip(panels, folds, ref, strict=True):
        plans = [(np.flatnonzero(f != i), np.flatnonzero(f == i)) for i in np.unique(f)]
        pred, coef[name] = predict(y, g, cell, design, plans, r, not parts)
        cv.equal(pred[0, side != "S"], r[side != "S"])
        parts.append((r, pred))
        print(name, ps.po.paired(y, slice(None), r, pred[0]), flush=True)
    result = ps.evaluate(args, folds, panels, parts, NAMES)
    layers = {layer: compare(y, (deck == layer) & (side == "S"), parts) for layer in ("F", "G")}
    result.update(
        protocol=PROTOCOL,
        panels=panels,
        sources=sources,
        methods=NAMES,
        fit_names=FITS,
        coefficients=coef,
        layers=layers,
        repeated=ub.jc.repeated(y, g, parts),
        coverage=vt.coverage(args, folds[-2], ref, parts),
        limits="Exploratory center selected after inspecting grouped development residuals. No leaderboard or private features.",
    )
    (cv.REPORT / "fore_section.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
