"""Fit latent locations conditional on observed services.

A passenger can stay at their berth or visit one of the facilities charged
to them. Neither venue membership nor exposure is observed. Fit the six-way
choice model and six conditional risks together, integrating out membership.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, softmax

from experiments.local_d14.evaluate import ROOT, odds
from experiments.receipt_index_directions_d05.run import FEES


def encode(ids, g):
    frame = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{f}.csv", usecols=lambda c: c != "Transported")
            for f in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(frame.PassengerId, ids)

    def cat(col):
        return pd.get_dummies(col.fillna("?"), dtype=float).to_numpy()

    cab = frame.Cabin.fillna(frame.Cabin.groupby(g).transform("first"))
    home = cat(frame.HomePlanet.fillna(frame.HomePlanet.groupby(g).transform("first")))
    route = cat(frame.Destination)
    deck = cat(cab.str[0])
    lane = cat(cab.str[0] + cab.str[-1])
    side = cab.str[-1].map({"P": -1.0, "S": 1.0}).fillna(0).to_numpy()
    age = frame.Age.fillna(27).to_numpy()
    age_nodes = np.exp(-0.5 * ((age[:, None] - [4, 11, 17, 22, 30, 45, 65]) / [4, 3, 3, 5, 7, 10, 12]) ** 2)
    group = np.bincount(g)[g]
    demographic = np.c_[
        np.ones(len(g)),
        0.6 * home,
        0.45 * deck,
        0.4 * side,
        0.3 * lane,
        0.32 * route,
        0.22 * age_nodes,
        0.2 * (group == 1),
        0.15 * np.log(group),
        0.25 * frame.VIP.eq(True).to_numpy(),
    ]
    # Occupied-cabin basis functions ordered separately on each deck and side.
    position = pd.to_numeric(cab.str.split("/").str[1]).groupby(cab.str[0] + cab.str[-1]).rank(pct=True)
    spline = np.clip(1 - abs(position.fillna(0.5).to_numpy()[:, None] * 10 - np.arange(11)), 0, 1)
    spatial = (lane[:, :, None] * spline[:, None, :]).reshape(len(g), -1)
    fees = frame[FEES].fillna(0).to_numpy()
    total = fees.sum(1)
    missing = frame[FEES].isna().to_numpy()
    asleep = frame.CryoSleep.eq(True).to_numpy()
    berth = np.c_[
        0.8 * lane,
        0.75 * spatial,
        0.5 * asleep,
        0.35 * (total == 0),
        0.4 * age_nodes,
        0.28 * asleep[:, None] * deck,
        0.3 * frame.CryoSleep.isna().to_numpy(),
        0.25 * missing,
    ]
    positive = fees > 0
    share = fees / (total[:, None] + 1)
    amount = np.log1p(fees)
    budget = np.where(total > 0, np.log((1 + total) / 900), 0.0)
    assignment = np.c_[
        demographic,
        0.22 * budget,
        0.18 * home * budget[:, None],
        0.25 * missing,
        0.18 * positive,
        0.21 * share,
        0.18 * np.log1p(positive.sum(1)),
    ]
    shape = np.stack(
        [
            0.4 * np.tanh((amount - 4) / 2),
            0.3 * share,
            0.22 * np.minimum(fees / 250.0, 1),
            0.25 * np.minimum(fees / 1000.0, 1),
            0.3 * (share > 0.5),
            0.22 * share * side[:, None],
        ],
        axis=2,
    )
    # Unobserved charges do not count as proof of a visit.
    prior = np.where(positive, 0.75 * (amount - np.log(140.0)), -100.0)
    return (demographic, berth, assignment, shape, prior), positive.any(1)


def fit(design, y, t, q, collapsed=False):
    def arrays(rows):
        return tuple(x[rows] for x in design)

    features = arrays(t)
    demo, berth, choice, shape, _ = features
    # Fixed control ties the five venue risks, while retaining all five choice scores.
    k = 2 if collapsed else 6
    shapes = [(demo.shape[1], k), (berth.shape[1],), (choice.shape[1], 5), (5, shape.shape[2])]
    ends = np.cumsum([np.prod(s) for s in shapes])

    def unpack(vec):
        return [p.reshape(s) for p, s in zip(np.split(vec, ends[:-1]), shapes)]

    def forecast(vec, block):
        a, b, c, d, e = block
        u, v, w, s = unpack(vec)
        relative = c @ w + np.einsum("ijk,jk->ij", d, s) + e
        mass = softmax(np.c_[np.zeros(len(a)), relative], axis=1)
        logits = a @ u
        logits[:, 0] += b @ v
        if collapsed:
            logits += np.array([0.8, -0.3])
            logits = logits[:, [0, 1, 1, 1, 1, 1]]
        else:
            logits += np.array([0.8, -2, 1.0, 1.0, -2.0, -2.0])
        risk = expit(logits)
        p = (mass * risk).sum(1).clip(1e-9, 1 - 1e-9)
        return p, mass, risk

    def objective(vec):
        p, mass, risk = forecast(vec, features)
        scale = mass * ((p - y[t]) / (p * (1 - p)))[:, None]
        z = scale * risk * (1 - risk)
        a = scale[:, 1:] * (risk[:, 1:] - p[:, None])
        zsum = np.c_[z[:, 0], z[:, 1:].sum(1)] if collapsed else z
        grads = [demo.T @ zsum, berth.T @ z[:, 0], choice.T @ a, np.einsum("ijk,ij->jk", shape, a)]
        return (
            np.sum(-np.log(np.where(y[t], p, 1 - p))) + 0.5 * vec @ vec,
            np.concatenate([r.ravel() for r in grads]) + vec,
        )

    result = minimize(
        objective, np.zeros(ends[-1]), jac=True, method="L-BFGS-B", options=dict(maxiter=280, ftol=1e-9)
    )
    if not result.success:
        raise RuntimeError(result.message)
    return forecast(result.x, arrays(q))[0]


def corrections(design, pay, y, t, q, p):
    control, multi = [odds(fit(design, y, t, q, c)) for c in (True, False)]
    absolute, relative = multi - odds(p), multi - control
    agreed = np.where(
        absolute * relative > 0, np.sign(relative) * np.minimum(abs(relative), abs(absolute)), 0.0
    )
    rules = dict(absolute=absolute, contrast=relative, agreement=agreed)
    gates = dict(all=np.ones(len(q), bool), pay=pay[q], zero=~pay[q])
    return {rule + "_" + tag: 0.25 * gap * mask for rule, gap in rules.items() for tag, mask in gates.items()}
