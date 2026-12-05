"""Estimate pair associations at fixed honest individual probabilities for bookings and nearby cabins."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_chain_d05.run import OUT, REPORT, FEES, data
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lookahead_boost_d05.residual import teacher_offset
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity


def adjacent(rows, number):
    rows = rows[np.lexsort((rows, number[rows]))]
    n = len(rows)
    count = np.zeros(n + 1, int)
    distance = np.zeros(n + 1)
    paired = np.zeros(n + 1, bool)
    for j in range(2, n + 1):
        count[j], distance[j] = count[j - 1], distance[j - 1]
        gap = number[rows[j - 1]] - number[rows[j - 2]]
        trial = count[j - 2] + 1, distance[j - 2] + gap
        if gap <= 3 and (trial[0], -trial[1]) > (count[j], -distance[j]):
            count[j], distance[j] = trial
            paired[j] = True
    result = []
    j = n
    while j > 1:
        if paired[j]:
            result.append(rows[j - 2 : j])
            j -= 2
        else:
            j -= 1
    return result


def pair_units(x, g, size, rows):
    double = rows[size[rows] == 2]
    actual = [
        double[pos] for pos in pd.Series(g[double]).groupby(g[double]).indices.values() if len(pos) == 2
    ]
    num = x.CabinNumber.to_numpy()
    solo = rows[
        (size[rows] == 1)
        & np.isfinite(num[rows])
        & x.Deck.iloc[rows].ne("__MISSING__").to_numpy()
        & x.Side.iloc[rows].ne("__MISSING__").to_numpy()
    ]
    nearby = []
    for positions in x.iloc[solo].groupby(["Deck", "Side"]).indices.values():
        nearby.extend(adjacent(solo[positions], num))
    pairs = np.array(actual + nearby)
    kind = np.r_[np.ones(len(actual), bool), np.zeros(len(nearby), bool)]
    assert len(np.unique(pairs)) == pairs.size
    np.testing.assert_array_equal(g[pairs[:, 0]] == g[pairs[:, 1]], kind)
    return pairs, kind


def design(x, p, paid, pairs, kind):
    a, b = pairs.T

    def equal(key):
        v = x[key].to_numpy()
        return (v[a] == v[b]) & (v[a] != "__MISSING__")

    age = x.Age.to_numpy()
    cabin = x.CabinNumber.to_numpy()
    return np.column_stack(
        [
            np.ones(len(a)),
            kind,
            equal("HomePlanet"),
            equal("Destination"),
            equal("CryoSleep"),
            ~paid[a] & ~paid[b],
            paid[a] & paid[b],
            np.nan_to_num(np.abs(age[a] - age[b]), nan=20).clip(0, 60) / 30,
            equal("Deck") & equal("Side") & (cabin[a] == cabin[b]),
            np.abs(p[a] - p[b]),
        ]
    )


def probabilities(marg, theta):
    a, b = marg.T
    scale = np.exp(theta)
    z = 1 + (scale - 1) * (a + b)
    d = np.sqrt(z * z - 4 * scale * (scale - 1) * a * b)
    both = 2 * scale * a * b / (z + d)
    table = np.column_stack([1 - a - b + both, b - both, a - both, both])
    assert np.isfinite(table).all() and np.all(table > 0)
    np.testing.assert_allclose(table[:, [2, 3]].sum(1), a, atol=1e-12)
    np.testing.assert_allclose(table[:, [1, 3]].sum(1), b, atol=1e-12)
    return table


def fit(x, marg, outcomes):
    k = 2 * outcomes[:, 0].astype(int) + outcomes[:, 1].astype(int)
    signs = np.array([1, -1, -1, 1])[k]
    penalty = np.full(x.shape[1], 8.0)
    penalty[0] = 1.0

    def fn(coef):
        squash = np.tanh(x @ coef / 5)
        table = probabilities(marg, 5 * squash)
        mass = table[np.arange(len(k)), k]
        d_joint11 = 1 / (1 / table).sum(1)
        grad = x.T @ (-signs * d_joint11 * (1 - squash**2) / mass) + penalty * coef
        return -np.log(mass).sum() + 0.5 * penalty @ coef**2, grad

    model = minimize(fn, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not model.success:
        raise RuntimeError(model.message)
    return model.x


def shuffled(pairs, kind, p, paid):
    rng = np.random.default_rng(441)
    copy = pairs.copy()
    mate = pairs[:, 1]
    strata = pd.DataFrame(dict(kind=kind, paid=paid[mate], risk=np.digitize(p[mate], [0.2, 0.4, 0.6, 0.8])))
    for part in strata.groupby(list(strata.columns)).indices.values():
        copy[part, 1] = mate[rng.permutation(part)]
    return copy


def forecasts(x, groups, size, paid, ids, y, best, t, q, tag):
    p = np.full(len(ids), np.nan)
    p[np.r_[t, q]] = expit(teacher_offset(tag, t, q, ids)).clip(0.001, 0.999)
    learn, train_kind = pair_units(x, groups, size, t)
    ask, kind = pair_units(x, groups, size, q)
    assert not np.intersect1d(groups[t], groups[q]).size
    uq = np.searchsorted(q, ask)
    np.testing.assert_array_equal(q[uq], ask)
    new = np.tile(p[q], (3, 1))
    perturb = shuffled(learn, train_kind, p, paid)
    fitted = {}
    predicted = [probabilities(p[ask], np.zeros(len(ask)))]
    for j, (name, pairs) in enumerate((("context", learn), ("constant", learn), ("shuffled", perturb))):
        a = design(x, p, paid, pairs, train_kind)
        z = design(x, p, paid, ask, kind)
        if name == "constant":
            a, z = a[:, :2], z[:, :2]
        coef = fit(a, p[pairs], y[pairs])
        table = probabilities(p[ask], 5 * np.tanh(z @ coef / 5))
        cov = table[:, -1] - np.prod(p[ask], axis=1)
        mate = p[ask[:, ::-1]]
        change = cov[:, None] * (best[ask[:, ::-1]] - mate) / (mate * (1 - mate))
        new[j, uq] = p[ask] + change
        predicted.append(table)
        fitted[name] = coef.tolist()
    assert np.all((new > 0) & (new < 1))
    path = OUT / f"{tag}_pairs.npz"
    np.savez_compressed(
        path,
        q=q,
        ids=ids[q],
        train=ids[t],
        train_pairs=learn,
        train_kind=train_kind,
        ask=ask,
        kind=kind,
        old=p[q],
        new=new,
        joint=predicted,
    )
    return p[q], new, np.stack(predicted), ask, kind, fitted


def main():
    ids, y, best, known, later = load_booking_conformity()
    x, groups, size, *_ = data(ids)
    paid = (x[FEES].to_numpy() > 0).any(1)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    scores = np.full((3, len(y)), np.nan)
    kinds = np.full(len(y), -1)
    losses = []
    report = dict(
        reference=59376537, protocol=sha256(REPORT / "pair_protocol.json"), folds={}, coefficients={}
    )
    for k in (4, 0, 1, 2, 3):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        old, new, j, ask, kind, coef = forecasts(x, groups, size, paid, ids, y, best, t, q, f"fold{k}")
        scores[:, q] = replay(best[q], old, new, 0.5, 1e-7)
        kinds[ask] = kind[:, None]
        target = 2 * y[ask[:, 0]].astype(int) + y[ask[:, 1]].astype(int)
        losses.append(-np.log(j[:, np.arange(len(target)), target]))
        report["folds"][str(k)] = comparison(y[q], best[q], scores[0, q])
        report["coefficients"][str(k)] = coef
        print(k, len(ask), report["folds"][str(k)]["net"], flush=True)
    np.testing.assert_array_equal(np.isfinite(scores), np.tile(known, (3, 1)))

    def stats(mask):
        return {
            name: comparison(y[mask], best[: len(y)][mask], p[mask])
            for name, p in zip(("context", "constant", "shuffled"), scores)
        }

    report.update(
        all=stats(known),
        actual_bookings=stats(kinds == 1),
        adjacent_solos=stats(kinds == 0),
        later=stats(later),
    )
    loss = np.concatenate(losses, axis=1).mean(1)
    report["joint_log_loss"] = dict(zip(("independent", "context", "constant", "shuffled"), loss))
    m = report["all"]["context"]
    report["full_fit"] = bool(
        loss[1] < loss[0]
        and m["net"] >= 0
        and (m["net"] > 0 or m["after_log_loss"] < m["before_log_loss"])
        and report["folds"]["4"]["net"] >= -1
    )
    if report["full_fit"]:
        t, q = np.arange(len(y)), np.arange(len(y), len(ids))
        old, new, *_ = forecasts(x, groups, size, paid, ids, y, best, t, q, "full")
        final = replay(best[q], old, new[0], 0.5, 1e-7)
        report["test_changes"] = int(((best[q] >= 0.5) != (final >= 0.5)).sum())
        freeze(
            ids[q], best[q], old, new[0], final, report, version="rank_first_neighbor_pair_odds", weight=0.5
        )
    (REPORT / "pairs.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        report["joint_log_loss"],
        {k: v["net"] for k, v in report["all"].items()},
        report["full_fit"],
        flush=True,
    )


if __name__ == "__main__":
    main()
