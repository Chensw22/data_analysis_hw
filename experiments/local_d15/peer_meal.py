"""Paired estimates of peer allocation contrasts with payer-level service permutations."""

import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import companion_sleep, signed_tariff
from experiments.local_d14.roster_contrasts import FEES
from experiments.local_d15 import curve as cv

SIGNS = ("cabin", "any", "same", "different", "route_cabin")
VALUES = ("gap", "personal", "direction", "positive", "loggap", "room", "food")
ARMS = [a + "_" + b for a in SIGNS for b in VALUES]
N = 999


def design(x, g, ids):
    assert "Transported" not in x
    _, i, j, *_ = companion_sleep.design(x, ids, g)
    money = x[FEES].to_numpy(float)
    keep = money[j].sum(1) > 0
    i, j = i[keep], j[keep]
    rows, u = np.unique(i, return_inverse=True)
    pay, v = np.unique(j, return_inverse=True)
    assert (cv.at.profiles(x, g)[0][pay] < 2).all()
    cv.equal(g[i], g[j])

    def rel(values):
        a = values.factorize()[0]
        return np.where((a[i] < 0) | (a[j] < 0), 0, np.where(a[i] == a[j], 1, -1))

    sign = rel(x.Deck + "/" + x.CabinNumber.astype("string") + "/" + x.Side)
    cv.equal(sign, rel(x.Deck))
    route = rel(x.Destination)
    signs = [sign, np.ones(len(i)), sign == 1, sign == -1, sign * route]
    maps = [csr_matrix((z / np.bincount(u)[u], (u, v)), shape=(len(rows), len(pay))) for z in signs]
    return rows, pay, money[pay], maps


def contrasts(a, maps):
    size, payers, _ = a.shape
    total = a.sum(2)
    room = a[:, :, 0]
    meal = a[:, :, 1]
    fields = np.stack(
        [
            (room - meal) / total,
            1 - 2 * (meal + a[:, :, 2]) / total,
            np.sign(room - meal),
            (room > 0).astype(int) - (meal > 0),
            np.log1p(room) - np.log1p(meal),
            room / total - 0.2,
            meal / total - 0.2,
        ],
        axis=1,
    )
    flat = fields.reshape(-1, payers)
    return np.stack([(m @ flat.T).T.reshape(size, len(VALUES), -1) for m in maps], axis=1).reshape(
        -1, maps[0].shape[0]
    )


def blocks(x, y, g, ids, p, rows):
    f = cv.folds(g, len(y))
    path = cv.OUT / "replay.npz"
    assert cv.b.sha256(path) == json.loads((cv.REPORT / "sixfold.json").read_text())["sha256"]
    with np.load(path) as a:
        cv.equal(ids[: len(y)], a["ids"])
        cv.equal(f, a["fold"])
        p = np.vstack([p, a["upward_prices"]])
    loc = np.full(len(y), -1)
    loc[rows] = np.arange(len(rows))
    for j, key in enumerate((*cv.up.PANELS, "sixfold")):
        iterator = (
            signed_tariff.teachers("new", x, y, g, ids, f)
            if key == "sixfold"
            else cv.at.blocks(x, y, g, ids, key)
        )
        folds = np.full(len(rows), -1)
        gradient = []
        weight = []
        for k, (t, q, pred) in enumerate(iterator):
            assert not np.intersect1d(g[t], g[q]).size
            a = loc[t]
            b = loc[q]
            test = b[b >= 0]
            assert (folds[test] < 0).all()
            folds[test] = k
            r = a >= 0
            z = np.zeros((2, len(rows)))
            z[0, a[r]] = y[t[r]] - pred[r]
            z[1, a[r]] = pred[r] * (1 - pred[r])
            gradient.append(z[0])
            weight.append(z[1])
        assert (folds >= 0).all()
        yield p[j, rows], folds, np.array(gradient).T, np.array(weight).T


def apply(z, part):
    p, f, d, w = part
    beta = (z @ d) / (16 + (z * z) @ w)
    shift = beta[:, f] * z
    pred = np.where(shift == 0, p, expit(logit(p) + shift))
    return pred, beta


def gains(parts, z, target):
    sums = np.zeros((len(z), 2))
    for part in parts:
        p = part[0]
        pred, _ = apply(z, part)
        sums[:, 0] += ((pred >= 0.5) == target).sum(1) - ((p >= 0.5) == target).sum()
        sums[:, 1] += np.log(np.where(target, pred / p, (1 - pred) / (1 - p))).sum(1)
    return (sums / len(parts)).reshape(-1, len(ARMS), 2)


def run():
    x, y, g, ids, p = cv.at.inputs()
    rows, pay, money, maps = design(x, g, ids)
    n = len(y)
    r = rows[rows < n]
    ordered = contrasts(money[None], maps)
    cv.equal(r, rows[: len(r)])
    total = dict(
        train=int(np.count_nonzero(ordered[0, : len(r)])),
        test=int(np.count_nonzero(ordered[0, len(r) :])),
        orders=int(len(np.unique(g[r[ordered[0, : len(r)] != 0]]))),
        payers=len(pay),
    )
    print(total, flush=True)
    z = ordered[:, : len(r)]
    parts = list(blocks(x, y, g, ids, p, r))
    result = [apply(z, b) for b in parts]
    ref = [(part[0], item[0]) for part, item in zip(parts, result, strict=True)]
    main, ok = cv.up.sleep_propensity.assess(y[r], g[r], [(a, b[:1]) for a, b in ref[:-1]], ["gap"])
    last, _ = cv.up.sleep_propensity.assess(y[r], g[r], [(ref[-1][0], ref[-1][1][:1])], ["gap"])
    actual = gains(parts[:-1], z, y[r])[0]
    compare = gains(parts[-1:], z, y[r])[0]
    np.testing.assert_allclose(actual[0], [main["gap"][u][0] for u in ("net", "log_gain")], atol=0.00051)
    rng = np.random.default_rng(20270211)
    null = []
    # A payer's permutation is shared by all relevant passengers and all folds.
    for i in range(0, N, 25):
        idx = rng.random((min(25, N - i), len(pay), 5)).argsort(2)
        fake = contrasts(np.take_along_axis(money[None], idx, axis=2), maps)
        null.append(gains(parts[:-1], fake[:, : len(r)], y[r]))
    null = np.vstack(null)

    def tail(a):
        return (1 + (a >= actual[0] - 1e-12).sum(axis=0)) / (len(a) + 1)

    maximum = tail(null.max(1))
    stats = dict(
        protocol="033afd6a",
        coverage=total,
        panels=cv.up.PANELS,
        names=ARMS,
        order=["mean", "lower", "upper"],
        metrics=["net", "log_gain"],
        previous=main["gap"],
        sixfold=last["gap"],
        previous_controls=actual.round(5).tolist(),
        sixfold_controls=compare.round(5).tolist(),
        slopes=[b[0].round(6).tolist() for _, b in result],
        repeats=N,
        unadjusted=tail(null[:, 0]).tolist(),
        maximum_tail=maximum.tolist(),
        advance=bool(ok and (maximum <= 0.05).all() and (compare[0] > 0).all()),
        limits="Screened in development. Permutation holds baseline predictions fixed. The 35-arm maximum does not adjust for all earlier experiments.",
    )
    print("primary", actual[0], compare[0], stats["unadjusted"], maximum, stats["advance"], flush=True)
    (cv.REPORT / "peer_meal.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
