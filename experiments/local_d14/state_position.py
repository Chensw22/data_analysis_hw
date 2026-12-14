"""Fit the same absolute starboard location to both conditional spending responses."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import age_transfer, pooled_states as ps, upward_prices as up
from experiments.local_d14.upward_prices import ar, REPORT, profiles, equal

NAMES = ("absolute", "prior", "relative", "port")


def designs(x, rows, arrays):
    X, Z, U, Q = arrays
    no = x.CabinNumber
    size = no.groupby(x.Deck + x.Side).transform("max")
    deck = x.Deck.fillna("?").to_numpy()
    side = x.Side.fillna("?").to_numpy()

    def basis(loc, s):
        u = (loc.fillna(0).to_numpy(float) - 950) / 150
        weight = np.exp(-0.5 * u * u) * np.isin(deck, ["F", "G"]) * (side == s)
        return (
            weight[rows, None]
            * np.c_[np.full(len(x), 2.0), u, u * u - 1, np.where(deck == "F", 1.0, -1.0)][rows]
        )

    absolute = basis(no, "S")
    yield arrays
    yield np.c_[X, absolute], Z, U, Q
    yield X, np.c_[Z, absolute], U, Q
    yield np.c_[X, basis(no / size * 1650, "S")], Z, U, Q
    yield np.c_[X, basis(no, "P")], Z, U, Q


def recall(key, k, ids, y, g, cell, digest):
    spec = ar.specs(key, k, y, g, ids, cell, digest)
    with np.load(ar.OUT / f"{key}{k}.npz") as z:
        for name, value in spec.items():
            equal(z[name], value)
        return z["q"], z["scores"][1]


def fits(data, t, q, y):
    return np.array([ps.fit(fields, t, q, y, "joint")[0] for fields in data])


def apply(inputs, reg, scores):
    _, _, raw, paid, food = inputs
    base = np.maximum.reduce([raw[0], raw[1], paid, food])
    flips = (base < 0.5) & (reg >= 0.6) & (scores >= 0.6)
    return np.where(flips, 0.5 * (reg + scores), food)


def run():
    x, y, g, ids, prior = age_transfer.inputs()
    cell = profiles(x, g)[0]
    digest = ar.tables(x, g)[1]
    n = len(y)
    rows, arrays = ps.design(x, g)
    variants = list(designs(x, rows, arrays))
    i = rows[rows < n]
    native, parts, totals = [], [], []
    old = json.loads((REPORT / "pooled_states.json").read_text())
    for key, p in zip(up.PANELS, prior, strict=True):
        fold, inputs = up.source(key, x, y, g, ids)
        reg = np.full(n, np.nan)
        v = np.full((1 + len(NAMES), n), np.nan)
        for k in np.unique(fold):
            t, q = np.flatnonzero(fold[i] != k), np.flatnonzero(fold[i] == k)
            sel, a = recall(key, int(k), ids, y, g, cell, digest)
            equal(sel, np.where((fold == k) & (cell[:n] < 4))[0])
            reg[sel] = a
            assert not np.intersect1d(g[i[t]], g[i[q]]).size
            v[:, i[q]] = fits(variants, t, q, y[i[t]])
        assert np.isfinite(v[:, i]).all()
        correct = ((v[:, i] >= 0.5) == y[i]).sum(1)
        assert correct[0] == old["correct"][old["panels"].index(key)][0]
        totals.append(correct.tolist())
        native.append((v[0, i], v[1:, i]))
        out = apply(inputs, reg, v)
        np.testing.assert_allclose(out[0], p, atol=1e-12, rtol=0)
        mixed = p.copy()
        mixed[i] = 0.5 * (p[i] + v[1, i])
        parts.append((p, np.vstack([out[1:], mixed])))
        print(key, correct, flush=True)
    standalone, ok = ps.sleep_propensity.assess(y[i], g[i], native, NAMES)
    transfer, ok2 = ps.sleep_propensity.assess(y, g, parts, (*NAMES, "average"))
    d = dict(
        protocol="acc68679",
        panels=up.PANELS,
        order=["mean", "lower", "upper"],
        native=standalone,
        correct_order=["old", *NAMES],
        correct=totals,
        transfer=transfer,
        advance=bool(ok and ok2),
        limits="The observed center and width were selected on reused outcomes before this comparison.",
    )
    (REPORT / "state_position.json").write_text(json.dumps(d, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
