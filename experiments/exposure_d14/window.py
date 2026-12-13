"""Test whether decks F and G share boundaries in absolute cabin numbers.

Exploratory. The overlap of the starboard high-rate intervals suggested the
initial boundary prior. All three checks reuse the outcomes noticed then.
Fit left and right transitions using only the training orders in each fold.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.exposure_d14.run import run
from experiments.lightpfn_d02.run import load_manifest
from experiments.local_d14.evaluate import ART, odds
from experiments.zone_d14.run import FEES


def encode(ids, g):
    x, _, groups, roster = load_manifest()
    np.testing.assert_array_equal(ids, roster)
    np.testing.assert_array_equal(g, groups)
    deck = x.Deck.fillna("?").to_numpy()
    right = x.Side.eq("S").fillna(False).to_numpy(bool)
    home = x.HomePlanet.fillna(x.HomePlanet.groupby(g).transform("first")).fillna("?")
    cost = x[FEES].fillna(0).to_numpy()
    total = cost.sum(1)
    pay = total > 0
    earth = home.eq("Earth").to_numpy(bool)
    cells = np.column_stack(
        [
            (deck == "G") & ~pay & earth,
            (deck == "G") & pay,
            (deck == "F") & pay & earth,
            (deck == "F") & pay & ~earth,
        ]
    )
    bank = np.flatnonzero(cells.any(1))
    cab = x.CabinNumber.iloc[bank]
    size = np.bincount(g)[g][bank]
    year = x.Age.iloc[bank].fillna(27).to_numpy()
    age = np.exp(-0.5 * ((year[:, None] - [4, 11, 17, 23, 32, 45, 60]) / [4, 3, 4, 5, 8, 10, 12]) ** 2)
    geo = np.c_[
        0.3 * pd.get_dummies(x.Destination.iloc[bank], dummy_na=True, dtype=float),
        0.32 * age,
        0.32 * np.log(size),
        0.32 * (size == 1),
        0.4 * pd.get_dummies(x.CryoSleep.iloc[bank], dummy_na=True, dtype=float),
    ]
    fees = cost[bank]
    summed = total[bank, None]
    money = np.c_[
        0.25 * x[FEES].iloc[bank].isna().to_numpy(),
        0.4 * np.log1p(fees),
        0.5 * (fees > 0),
        0.8 * fees / (summed + 1),
        0.48 * np.tanh((fees - 450) / 180),
        0.3 * np.log1p(summed),
    ]
    features = np.c_[geo, money]
    f = deck[bank] == "F"
    by_cell = cells[bank].astype(float)
    baseline = np.c_[
        1.5 * by_cell,
        0.28 * right[bank, None] * by_cell,
        features,
        0.44 * (by_cell[:, :, None] * features[:, None, :]).reshape(len(bank), -1),
    ]
    # Amplitudes can differ across groups. All share the same two boundaries.
    strength = np.c_[np.ones(len(bank)), 1.2 * by_cell, 0.5 * features]
    absolute = cab.to_numpy(float)
    lane = x.Deck + x.Side
    relative = absolute / x.CabinNumber.groupby(lane).transform("max").iloc[bank].to_numpy() * 1700
    booking = 1700 * g[bank] / g.max()
    coordinates = dict(absolute=absolute, relative=relative, booking=booking)
    lookup = np.full(len(g), -1)
    lookup[bank] = np.arange(len(bank))
    return (baseline, strength, coordinates, lookup, f, right[bank]), cells


def window(shape, position):
    left, right = 650 + 120 * shape[0], 1200 + 120 * shape[1]
    scale = expit(shape[2] - 0.5)
    width = 15 + 150 * scale
    a, b = (position - left) / width, (right - position) / width
    rise, fall = expit(a), expit(b)
    effect = rise * fall
    grad = np.c_[
        -120 * (1 - rise), 120 * (1 - fall), -150 * scale * (1 - scale) * ((1 - rise) * a + (1 - fall) * b)
    ]
    return effect, grad * (effect / width)[:, None]


def fit(x, z, starboard, position, labels, t, q):
    a = x.shape[1]
    u, v = x[t], z[t] * starboard[t, None]

    def loss(beta):
        h, dh = window(beta[-3:], position[t])
        amplitude = v @ beta[a:-3]
        logit = u @ beta[:a] + amplitude * h
        diff = expit(logit) - labels
        value = (np.logaddexp(0, logit) - logit * labels).sum() + 0.5 * beta @ beta
        slope = np.r_[u.T @ diff, v.T @ (h * diff), dh.T @ (amplitude * diff)] + beta
        return value, slope

    result = minimize(
        loss, np.zeros(a + z.shape[1] + 3), jac=True, method="L-BFGS-B", options=dict(maxiter=420, ftol=1e-10)
    )
    if not result.success:
        raise RuntimeError(result.message)
    b = result.x
    return x[q] @ b[:a] + window(b[-3:], position[q])[0] * (z[q] @ b[a:-3])


def corrections(info, cells, y, t, q, p):
    x, z, coords, lookup, deck_f, starboard = info
    train = t[lookup[t] >= 0]
    use = cells[q].any(1)
    use[use] &= starboard[lookup[q[use]]]
    i, j = lookup[train], lookup[q[use]]
    preds = {name: fit(x, z, starboard, coord, y[train], i, j) for name, coord in coords.items()}
    own = np.empty(len(j))
    for f in [True, False]:
        a, b = deck_f[i] == f, deck_f[j] == f
        own[b] = fit(x, z, starboard, coords["absolute"], y[train[a]], i[a], j[b])
    goal = preds["absolute"]
    raw = goal - odds(p[use])
    relative = goal - preds["relative"]
    ordered = goal - preds["booking"]
    shared = goal - own
    proposals = dict(direct=raw, aligned=relative, transfer=shared)
    # Require the absolute-coordinate contrast to agree against each control.
    signs = np.sign(raw)
    cap = np.min(signs * np.stack([raw, relative, ordered, shared]), axis=0)
    proposals["joint"] = signs * np.maximum(cap, 0)
    shifts = {}
    for name, gap in proposals.items():
        partial = 0.5 * signs * np.clip(signs * gap, 0, abs(raw))
        d = np.zeros(len(q))
        d[use] = partial
        for tag, gate in [("all", use), ("paid", cells[q, 1:].any(1)), ("unbilled", cells[q, 0])]:
            shifts[f"{name}_{tag}"] = d * gate
    return shifts


if __name__ == "__main__":
    with threadpool_limits(1):
        run(encode, corrections, ART / "window_d14")
