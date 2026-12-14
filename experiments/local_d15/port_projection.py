"""Smooth query logits without learning any adjustment from held-out outcomes."""

import json
import numpy as np
from scipy.special import logit, expit
from threadpoolctl import threadpool_limits
from experiments.local_d14.roster_contrasts import FEES
from experiments.local_d15.matched_cabins import cv, panels

RIDGE = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
ARMS = ("project", "half", "position", "reverse", "final")


def similarities(x):
    assert "Transported" not in x

    def same(v):
        return np.equal.outer(v, v).astype(float)

    def smooth(v, width):
        return np.exp(-0.5 * ((v[:, None] - v) / width) ** 2)

    year = x.Age.fillna(-1).to_numpy(float)
    band = np.digitize(year, [0, 1, 5, 13, 18, *range(25, 80, 5), 80])
    known = same(year >= 0)
    age = (same(band) + known * smooth(year, 4)) / 2
    status = x.HomePlanet.fillna("?") + "/" + x.VIP.fillna("?")
    fees = x[FEES].isna().to_numpy() @ (2 ** np.arange(5))
    common = age + same(status.to_numpy()) + same(fees) + same(x.BookingSize.to_numpy())
    for col in (x.Destination, x.CryoSleep):
        common += same(col.fillna("?").to_numpy())
    position = smooth(x.CabinNumber.to_numpy(float), 150)
    return tuple((k + k * k) / 2 for k in (common / 6, (common + position) / 7))


def projection(K, orders, values):
    # Solve leave-one-order-out ridge regression using the block inverse identity.
    groups, idx, counts = np.unique(orders, return_inverse=True, return_counts=True)
    multiple = [np.flatnonzero(idx == j) for j in range(len(groups)) if counts[j] > 1]
    d, U = np.linalg.eigh(K)
    errors, steps = [], []
    for penalty in RIDGE:
        inv = (U / (d + penalty)) @ U.T
        u = inv.sum(1)
        L = inv - np.outer(u, u) / u.sum()
        fitted = L @ values
        residual = fitted / L.diagonal()[:, None]
        for block in multiple:
            residual[block] = np.linalg.solve(L[np.ix_(block, block)], fitted[block])
        errors.append((residual**2).sum(0))
        steps.append(-penalty * fitted)
    chosen = np.argmin(errors, axis=0)
    return np.array(steps)[chosen, :, np.arange(len(chosen))], np.array(RIDGE)[chosen]


def adjust(x, orders, base, final):
    K, R = similarities(x)
    inputs = logit(np.c_[base, final])
    (smooth, last), choice = projection(K, orders, inputs)
    (position,), other = projection(R, orders, inputs[:, :1])
    step = np.stack([smooth, 0.5 * smooth, position, -smooth, last])
    return expit(inputs[:, 1] + step), np.r_[choice, other].tolist()


def run():
    x, y, g, ids, base = cv.at.inputs()
    pop = (cv.at.profiles(x, g)[0] == 4) & (x.Deck.eq("G") & x.Side.eq("P")).fillna(False).to_numpy(bool)
    i = np.flatnonzero(pop[: len(y)])
    assert len(i) == 833
    parts = []
    penalty = {}
    for key, f, p, r in panels(y, g, ids, base):
        out = np.full((len(ARMS), len(i)), np.nan)
        penalty[key] = []
        for h in np.unique(f):
            z = f[i] == h
            j = i[z]
            assert not np.intersect1d(g[j], g[: len(f)][f != h]).size
            out[:, z], choice = adjust(x.iloc[j], g[j], r[j], p[j])
            penalty[key].append(choice)
        assert np.isfinite(out).all()
        parts.append((p[i], out))

    def score(parts):
        return cv.up.sleep_propensity.assess(y[i], g[i], parts, ARMS)

    earlier, ok = score(parts[:-1])
    last, _ = score(parts[-1:])
    old = np.stack([a >= 0.5 for a, _ in parts]) == y[i]
    new = np.stack([b >= 0.5 for _, b in parts], axis=1) == y[i]
    result = dict(
        protocol="67f1a312",
        train=len(i),
        test=int(pop[len(y) :].sum()),
        arms=ARMS,
        order=["mean", "lower", "upper"],
        penalty_order=["project", "final", "position"],
        penalties=penalty,
        previous=earlier,
        sixfold=last,
        wrong_before=int((~old.any(0)).sum()),
        wrong_after=(~new.any(1)).sum(1).tolist(),
        all_fixed=(~old.any(0) & new.all(1)).sum(1).tolist(),
        all_lost=(old.all(0) & ~new.any(1)).sum(1).tolist(),
        advance=bool(ok and all(last["project"][k][0] > 0 for k in ("net", "log_gain"))),
        limits="Within-query transductive development. The seven validation schedules reuse the same labels.",
    )
    (cv.REPORT / "port_projection.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
