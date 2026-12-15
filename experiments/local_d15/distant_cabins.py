"""Select a lag, passenger group and side only on the fitting orders, then use training residuals."""

import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import previous_solo as prev
from experiments.local_d14.roster_contrasts import FEES
from experiments.local_d15.previous_solo import cv, sc, REPEAT

PROTOCOL = "984016c0"
NAMES = ("both", "lower", "higher", "reverse", "whole_side")
RANGES = ("all", "not_child", "solo", "child", "party")
DRAWS = 4000
SEED = 49
LIMIT = 1510
LAGS = 299
ORDER = ("sixfold", "twelvefold", *REPEAT)


def features(x, g, ids):
    assert "Transported" not in x and "Name" not in x
    active = (cv.at.profiles(x, g)[0] == 4) & x.Deck.eq("G").to_numpy(bool, na_value=False)
    size = np.bincount(g)[g]
    side = x.Side.eq("S").to_numpy(bool, na_value=False)
    pos = x.CabinNumber.fillna(-1).to_numpy(int)
    key = pos[active] + LIMIT * side[active]
    assert np.all((pos[active] >= 0) & (pos[active] < LIMIT))
    assert x.Side[active].notna().all()
    cv.equal(len(np.unique(key)), len(np.unique(g[active])))
    cv.equal(len(np.unique(np.c_[key, g[active]], axis=0)), len(np.unique(key)))
    sleep = x.CryoSleep.eq("True").to_numpy(bool, na_value=False)
    u = x[FEES].sum(axis=1).eq(0).to_numpy(bool)
    child = x.Age.to_numpy(float) < 13
    solo = size == 1

    def others(labels):
        return np.bincount(g, weights=labels)[g] - labels

    def hot(v):
        return pd.get_dummies(v, dummy_na=True, dtype=float).to_numpy()

    a = hot(np.digitize(x.Age.fillna(100).to_numpy(float), [1, 5, 13, 18, 25, 35, 45, 55, 95]))
    d = hot(x.Destination)
    curve = side[:, None] * np.exp(-0.5 * ((pos[:, None] - np.arange(100, 1500, 100)) / 100) ** 2)
    X = np.c_[
        np.ones(len(g)),
        side,
        curve,
        a,
        d,
        sleep,
        x.CryoSleep.isna().to_numpy(),
        solo,
        np.log(size),
        others(sleep),
        others(u),
        others(child),
        others(u & sleep),
        d * side[:, None],
        d * (~child[:, None]),
        np.char.endswith(np.asarray(ids, dtype=str), "_01"),
    ]
    groups = np.stack(
        [
            group & region
            for group in (active, active & ~child, active & solo, active & child, active & ~solo)
            for region in (side, ~side)
        ]
    )
    return active, pos, groups, X


def errors(X, labels):
    def objective(beta):
        h = X @ beta
        return np.logaddexp(0.0, h).sum() - labels @ h + 1.5 * (beta @ beta), X.T @ (
            expit(h) - labels
        ) + 3 * beta

    res = minimize(objective, np.zeros(X.shape[1]), method="L-BFGS-B", jac=True)
    assert res.success
    h = X @ res.x
    return labels - expit(h), h


def autocorr(w):
    spectrum = np.fft.rfft(w, n=3072, axis=-1)
    return np.fft.irfft(np.abs(spectrum) ** 2, n=3072, axis=-1)[..., 1 : LAGS + 1]


def scan(w):
    v = autocorr(w * w)
    return autocorr(w) / np.sqrt(np.maximum(v, 1e-14))


def bank(z, pos, membership):
    w = np.stack([np.bincount(pos[a], weights=z[a], minlength=LIMIT) for a in membership])
    score = scan(w)
    return w, score


def exposure(j, lag, w, pos, member):
    row = w[j]
    outer = np.pad(row, lag)
    fields = np.zeros((2, len(pos)))
    k = pos[member[j]]
    fields[:, member[j]] = np.stack((outer[k], outer[k + 2 * lag]))
    return fields


def select(score):
    j, d = np.unravel_index(np.abs(score).argmax(), score.shape)
    return int(j), int(d + 1)


def label(j):
    return RANGES[j // 2] + "_" + ("S", "P")[j % 2]


def train(data, t, y_train, q):
    _, pos, member, X = data
    err, h = errors(X[t], y_train)
    w, score = bank(err, pos[t], member[:, t])
    records = []
    predicted = []
    for scores in (score, score[:2]):
        j, d = select(scores)
        z = exposure(j, d, w, pos, member)
        a = z[:, t].sum(0)
        b = float(sc.fit(a[:, None], h, y_train)[0])
        # For a symmetric match each undirected training pair contributes twice.
        cross = w[j, :-d] * w[j, d:]
        np.testing.assert_allclose(err @ a, 2 * cross.sum(), rtol=0, atol=1e-10)
        np.testing.assert_allclose(cross.sum() / np.linalg.norm(cross), score[j, d - 1], atol=1e-9)
        u = b * z[:, q]
        total = u.sum(0)
        if len(predicted) == 0:
            predicted.extend([total, u[0], u[1], -total])
        else:
            predicted.append(total)
        records.append(
            dict(
                group=label(j),
                lag=d,
                stat=round(float(score[j, d - 1]), 6),
                pairs=int(np.count_nonzero(cross)),
                beta=round(b, 6),
                covered=int((total != 0).sum()),
            )
        )
    return np.stack(predicted), records


def panel(y, g, data, fold, p):
    active = data[0][: len(y)]
    out = np.tile(p, (len(NAMES), 1))
    details = []
    for k in np.unique(fold):
        t = np.flatnonzero(active & (fold != k))
        q = np.flatnonzero(active & (fold == k))
        assert not np.intersect1d(g[t], g[: len(y)][fold == k]).size
        shifts, records = train(data, t, y[t], q)
        out[:, q] = np.where(shifts != 0, expit(logit(p[q]) + shifts), p[q])
        details.append(records)
    return (p, out), details


def check_null(data, y, g):
    active, pos, member, X = data
    i = np.flatnonzero(active[: len(y)])
    group, code = np.unique(g[i], return_inverse=True)
    cv.equal([len(i), len(group)], [1680, 1280])
    z, _ = errors(X[i], y[i])
    w, score = bank(z, pos[i], member[:, i])
    j, d = select(score)
    maximum = abs(score[j, d - 1])
    rng = np.random.default_rng(SEED)
    lookup = np.zeros(w.shape, int)
    for r, a in enumerate(member[:, i]):
        lookup[r, pos[i[a]]] = code[a]
    exceed = np.zeros(2, int)
    for _ in range(DRAWS // 50):
        signs = rng.choice([-1.0, 1.0], (50, len(group)))
        # One sign for a booking across every overlapping group. Norms stay fixed.
        draws = np.abs(autocorr(w * signs[:, lookup])) / np.sqrt(np.maximum(autocorr(w * w), 1e-14))
        exceed += np.sum(np.c_[draws.max((1, 2)), draws[:, j].max(1)] >= maximum - 1e-10, 0)
    rows = i[member[j, i]]
    r, c = np.where(pos[rows, None] + d == pos[rows])
    assert (g[rows[r]] != g[rows[c]]).all()
    pairs = np.bincount(2 * y[rows[r]].astype(int) + y[rows[c]], minlength=4)
    return dict(
        group=label(j),
        lag=d,
        score=float(score[j, d - 1]),
        pairs=pairs.tolist(),
        draws=DRAWS,
        seed=SEED,
        exceed_all_then_subgroup=exceed.tolist(),
        fractions=((1 + exceed) / (1 + DRAWS)).tolist(),
    )


def assess(y, g, pairs):
    stats, a = cv.up.sleep_propensity.assess(y, g, pairs, NAMES)
    blocks, b = cv.up.sleep_propensity.assess(y, (g - 1) // 128, pairs, NAMES)
    for key, v in stats.items():
        v["nets"] = np.subtract(v["fixed"], v["harmed"]).tolist()
        for metric in ("net", "log_gain"):
            v["block_" + metric] = blocks[key][metric]
        print(key, v["nets"], v["by_split_log_gain"], flush=True)
    return stats, a and b


def run():
    x, y, g, ids = cv.b.load_manifest()
    data = features(x, g, ids)
    yy, groups, p, names, folds, sha = prev.po.load()
    cv.equal(yy, y)
    cv.equal(groups, g[: len(y)])
    order = np.unique(groups, return_inverse=True)[1]
    records = {}
    pairs = []
    for key in ORDER:
        j = names.index(key)
        pair, records[key] = panel(y, g, data, folds[j, order], p[j])
        pairs.append(pair)
        print(key, [(a["group"], a["lag"]) for a, _ in records[key]], flush=True)
    primary, ok = assess(y, groups, pairs[:2])
    replication, _ = assess(y, groups, pairs[2:])
    top = primary[NAMES[0]]
    second = replication[NAMES[0]]
    passed = (
        ok
        and min(top["nets"] + top["by_split_log_gain"]) > 0
        and min(second["net"][0], second["log_gain"][0]) > 0
    )
    check = check_null(data, y, g)
    print(check, flush=True)
    report = dict(
        protocol=PROTOCOL,
        sources=sha,
        order=ORDER,
        primary=primary,
        replication=replication,
        records=records,
        exploratory=check,
        advance=bool(passed),
        limits="The global scan was exploratory. The sign diagnostic covers only 2990 specified comparisons. Partitions share outcomes.",
    )
    (cv.REPORT / "distant_cabins.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
