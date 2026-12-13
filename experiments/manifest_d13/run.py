"""Independent deck G nonpayer specialist with cabin anomaly boundaries learned from separate bookings."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from scipy.optimize import minimize

from threadpoolctl import threadpool_limits
from scored_partner_incumbent import load
from scored_category_incumbent import load as latest
from experiments.receipt_index_directions_d05.run import get_rows


def features(ids):
    x = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{s}.csv").drop(columns="Transported", errors="ignore")
            for s in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(ids, x.PassengerId)
    group = x.PassengerId.str[:4].astype(int)
    deck, index, side = [x.Cabin.str.split("/").str[i] for i in range(3)]
    side = side.fillna(side.groupby(group).transform("first"))
    lane = (deck + side).fillna("?")
    bills = x[["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]].fillna(0).to_numpy()
    payer = bills.sum(axis=1) > 0
    position = pd.to_numeric(index)
    scaled = ((position + 0.5) / (position.groupby(lane).transform("max") + 1)).fillna(0.5)
    relative = 0.5 * (scaled + (group - 0.5) / group.max())

    def one(col):
        return pd.get_dummies(col, dtype=float).to_numpy()

    # Compare destination and age responses on opposite sides of an abrupt
    # anomaly, whose interval is found independently in each training fold.
    age = x.Age.fillna(28).to_numpy()
    route = one(x.Destination)
    route = route - route.mean(axis=0)
    cohort = np.column_stack(
        [
            route,
            (age <= 5) - 0.06,
            ((age >= 6) & (age <= 12)) - 0.06,
            ((age >= 13) & (age <= 18)) - 0.13,
            (age >= 45) - 0.15,
        ]
    )

    def tensor(left, right):
        return (left[:, :, None] * right[:, None, :]).reshape(len(x), -1)

    sleep = x.CryoSleep.map({True: 1.0, False: 0.0}).fillna(0.5).to_numpy()
    size = group.groupby(group).transform("size").to_numpy()
    peers = np.c_[age < 13, sleep, payer, age > 34]

    def companion(a):
        sums = pd.DataFrame(a).groupby(group).transform("sum").to_numpy()
        return (sums - a) / np.maximum(size[:, None] - 1, 1)

    shared = companion(peers)
    side_s = side.eq("S").to_numpy(dtype=float) - 0.5
    conf = np.c_[cohort, (age - 28) / 30, sleep - 0.5, (size == 1) - 0.5]
    base = np.c_[
        1.0 + 0.0 * age,
        0.7 * side_s,
        0.7 * conf,
        0.2 * tensor(route, conf[:, 3:]),
        0.3 * conf * side_s[:, None],
    ]
    family = np.c_[
        0.28 * shared,
        0.25 * np.log(size),
        0.14 * tensor(shared, route),
        0.16 * shared * (sleep - 0.5)[:, None],
    ]
    gradient = (relative.to_numpy(), lane.to_numpy(), cohort)
    eligible = deck.eq("G").to_numpy() & ~payer
    return group.to_numpy(), payer, eligible, base, family, gradient


def rings(y, t, g, payer):
    relative, lane, cohort = g
    result = np.zeros((len(lane), 2))
    for name in ("GP", "GS"):
        q = t[lane[t] == name]
        if len(q) < 60:
            continue
        order = q[np.argsort(relative[q])]
        paid = payer[order]
        # Two marginal rates per lane. Test labels are never used.
        low = np.array([np.mean(y[order[paid == i]]) if (paid == i).any() else 0.5 for i in (0, 1)])[
            paid.astype(int)
        ]
        v = relative[order]
        bins = np.arange(0.0, 1.001, 0.01)
        left = np.searchsorted(v, bins)
        delta = np.r_[0, np.cumsum(y[order] - low)][left]
        mass = np.r_[0, np.cumsum(low * (1.0 - low))][left]

        def diff(x):
            return x[None, :] - x[:, None]

        width = diff(bins)
        score = diff(delta) / np.sqrt(diff(mass).clip(0) + 4.0)
        score[(width < 0.08) | (width > 0.5)] = -np.inf
        i, j = np.unravel_index(np.argmax(score), score.shape)
        coverage = ((v >= bins[i]) & (v < bins[j])).mean()
        inside = (relative >= bins[i]) & (relative < bins[j])
        ix = lane == name
        strength = np.clip((score[i, j] - 1.0) / 4.0, 0.1, 1.0)
        result[ix, 0] = (inside[ix].astype(float) - coverage) * strength
        result[ix, 1] = strength * np.exp(
            -0.5 * ((relative[ix] - 0.5 * (bins[i] + bins[j])) / (0.45 * width[i, j])) ** 2
        )
    return np.c_[1.5 * result, 0.25 * cohort * result[:, 0, None]]


def fit(x, t, q, y):
    xc = x[t].copy()

    def objective(w):
        v = xc @ w
        return (np.logaddexp(0.0, v) - y[t] * v).sum() + 0.5 * w @ w, xc.T @ (expit(v) - y[t]) + w

    opt = minimize(
        objective,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1.0e-11, "maxiter": 250},
    )
    assert opt.success, opt.message
    return x[q] @ opt.x


def compute(tag, y, parts):
    t, q = get_rows(tag)
    groups, payer, eligible, base, family, g = parts
    assert not np.intersect1d(groups[t], groups[q]).size
    h = rings(y, t, g, payer)
    train = t[eligible[t]]
    core = fit(np.c_[base, h], train, q, y)
    aug = fit(np.c_[base, h, family], train, q, y)
    return q, np.column_stack([core, aug, aug - core])


def report(name, y, p, delta, hold):
    n = len(y)
    hit = (p[:n] >= 0.5) == y
    for w in [0.25, 0.5, 0.75, 1.0]:
        v = expit(logit(p) + w * delta)
        change = (v >= 0.5) != (p >= 0.5)
        repair = np.sum(change[:n] & hold & ~hit)
        harmed = np.sum(change[:n] & hold & hit)

        def ll(a):
            return -np.log(np.where(y[hold], a[:n][hold], 1.0 - a[:n][hold])).sum()

        print(
            name,
            w,
            repair,
            harmed,
            repair - harmed,
            change[n:].sum(),
            round(ll(p) - ll(v), 3),
            flush=True,
        )


def main():
    ids, y, actual, known, _ = latest()
    X = features(ids)
    n = len(y)
    q, tdata = compute("full", y, X)
    assert np.array_equal(q, np.arange(n, len(ids)))
    for prefix in ("fold", "alt"):
        old_ids, old_y, p, k, _ = load(alternate=prefix == "alt")
        np.testing.assert_array_equal(ids, old_ids)
        np.testing.assert_array_equal(y, old_y)
        bank = np.full((len(ids), tdata.shape[1]), np.nan)
        bank[q] = tdata
        for ix in range(5):
            sub, delta = compute(prefix + str(ix), y, X)
            bank[sub] = delta
        np.testing.assert_array_equal(k, np.isfinite(bank[:n, 0]))
        p[n:] = actual[n:]

        def effect(reference, j):
            return np.where(X[2], bank[:, j] - (logit(reference) if j < 2 else 0.0), 0.0)

        for j, key in enumerate(("core", "family", "shift")):
            report(prefix + " " + key, y, p, effect(p, j), k)
            if prefix == "fold":
                report("latest " + key, y, actual, effect(actual, j), known)
    out = Path(__file__).with_name("prediction.npz")
    fields = dict(ids=ids[n:], parent=actual[n:], eligible=X[2][n:], specialist=tdata)
    if not out.exists():
        np.savez_compressed(out, **fields)
    with np.load(out) as packet:
        for key, values in fields.items():
            np.testing.assert_array_equal(packet[key], values)
        p = packet["parent"]
        use = packet["eligible"]
        z = packet["specialist"][:, 0]
        # A 50:50 log-odds blend is positive iff p + expit(z) >= 1.
        result = np.where(use, expit(0.5 * (logit(p) + z)), p)
        np.testing.assert_array_equal(result >= 0.5, np.where(use, p + expit(z) >= 1, p >= 0.5))
        print("rows, eligible, changed", len(p), use.sum(), np.sum((p >= 0.5) != (result >= 0.5)))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
