"""Test a shared spending curve with trainable normalization by the total bill."""

import json
import numpy as np
from scipy.special import expit, log_expit, ndtr
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from experiments.local_d14.roster_contrasts import FEES
from experiments.local_d15 import combined_neighbors as cn, linear_location as lin
from experiments.local_d15.linear_location import cv

NAMES = ("power", "linear", "europa", "earth_mars")


def design(x, g, ids):
    pay, _, (_, _, _, _, Z, V) = lin.design(x, g, ids)
    roster, (_, _, prior, ratio) = cv.up.pooled_states.design(x, g)
    eu = roster[(x.HomePlanet.iloc[roster].eq("Europa") & x.Deck.iloc[roster].notna()).to_numpy(bool)]
    i = np.r_[pay, eu]
    assert not np.intersect1d(pay, eu).size
    r = np.searchsorted(roster, eu)
    cv.equal(roster[r], eu)
    loc = x.iloc[i]
    home = loc.HomePlanet.map({"Earth": 0, "Mars": 1, "Europa": 2}).to_numpy(int)
    reg, space, _, _ = lin.registration(x, g)
    u = (loc.CabinNumber.to_numpy(float) - 165) / 60
    side = (loc.Deck + loc.Side).eq("CS").to_numpy(bool) * np.exp(-0.5 * u * u)
    deck = loc.Deck.to_numpy()[:, None] == np.array(list("ABC"))
    vip = loc.VIP.eq("True").fillna(False).to_numpy(float)
    context = np.c_[reg[i], 0.6 * (home == 1), 0.6 * (home == 2), 0.34 * vip, 0.4 * deck]
    base = np.c_[context, space[i], 2 * side, u * side, (u * u - 1) * side]
    v = np.r_[V, prior[r] + ratio[r]]
    evidence = np.vstack([Z[:, -2:], 0.3 * np.c_[prior[r], ratio[r]]])
    gate = np.c_[0.7 * context, evidence]
    fee = loc[FEES].to_numpy(float) / 1000
    amount = fee.sum(1)
    assert (amount > 0).all() and np.isfinite(base).all()
    return i, home, (base, 3 * fee, np.log(amount), gate, v)


def parts(theta, arrays):
    X, F, L, Z, V = arrays
    a, b, c, h = np.split(theta, [X.shape[1], X.shape[1] + 5, len(theta) - 2])
    spending = (F @ b) * np.exp(-h[1] * L)
    low = X @ a + spending
    return low, low + 3 * h[0], V + Z @ c, spending


def objective(theta, arrays, labels):
    X, F, L, Z, _ = arrays
    lo, hi, u, amount = parts(theta, arrays)
    sign = 2.0 * labels - 1
    a, s = lin.response(sign * lo, False)
    b, t = lin.response(sign * hi, False)
    high = b + log_expit(u)
    value = np.logaddexp(a + log_expit(-u), high)
    w = np.exp(high - value)
    up = w * sign * t
    slope = (1 - w) * sign * s + up
    grad = np.r_[
        X.T @ slope,
        F.T @ (np.exp(-theta[-1] * L) * slope),
        Z.T @ (w - expit(u)),
        3 * up.sum(),
        -slope @ (L * amount),
    ]
    penalty = theta.copy()
    penalty[-1] *= 4
    return 0.5 * theta @ penalty - value.sum(), penalty - grad


def fit(arrays, labels):
    n = arrays[0].shape[1]
    init = np.zeros(n + 5 + arrays[3].shape[1] + 2)
    init[0] = -0.5
    init[n : n + 5] = [-0.6, 0.25, 0.25, -1.0, -1.0]
    init[-2] = 1.0
    bounds = [(None, None)] * len(init)
    bounds[n : n + 5] = [(None, 0), (0, None), (0, None), (None, 0), (None, 0)]
    bounds[-2] = (0, None)
    for end in (0.0, 1.0):
        bounds[-1] = (0.0, end)
        opt = minimize(
            objective,
            init,
            args=(arrays, labels),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options=dict(maxiter=1500, ftol=1e-11, maxcor=25),
        )
        assert opt.success, opt.message
        init = opt.x
        yield init


def forecasts(i, home, arrays, y, g, ids, base):
    inside = np.flatnonzero(i < len(y))
    index = i[inside]
    cv.equal(np.bincount(home[inside]), [2403, 797, 944])
    result = []
    powers = []
    for name, f, _ in lin.panels(y, g, ids, base):
        p = np.full((2, len(index)), np.nan)
        for k in np.unique(f):
            t = inside[f[index] != k]
            q = np.flatnonzero(f[index] == k)
            assert not np.intersect1d(g[i[t]], g[index[q]]).size
            for j, theta in enumerate(fit([v[t] for v in arrays], y[i[t]])):
                a, b, d, _ = parts(theta, [v[inside[q]] for v in arrays])
                w = expit(d)
                p[j, q] = (1 - w) * ndtr(a) + w * ndtr(b)
                if j:
                    powers.append(float(theta[-1]))
        assert np.isfinite(p).all()
        result.append(p)
        print(name, powers[-len(np.unique(f)) :], flush=True)
    return index, home[inside], np.stack(result, axis=1), powers


def evaluate(index, h, pred, ref, y, g, powers):
    before = ref[-1]
    pure = ref[2][:, index]
    adjusted = 0.75 * pure + 0.25 * pred[::-1]
    out = np.tile(before, (len(NAMES), 1, 1))
    out[:2][:, :, index] = adjusted
    for j, mask in enumerate((h == 2, h != 2), start=2):
        out[j][:, index[mask]] = adjusted[0][:, mask]
    np.testing.assert_allclose(out[0] - before, (out[2] - before) + (out[3] - before), atol=1e-14, rtol=0)
    baseline = (before >= 0.5) == y
    current = (out >= 0.5) == y
    mistakes = ~current.any(1)
    common = ~baseline.any(0)
    assert common.sum() == 895 and baseline[-1].sum() == 7497
    paired = list(zip(before, out.transpose(1, 0, 2), strict=True))
    score = cv.up.sleep_propensity.assess
    prev, ok = score(y, g, paired[:-1], NAMES)
    last, _ = score(y, g, paired[-1:], NAMES)
    metrics = all(last["power"][m][0] > 0 for m in ("net", "log_gain"))
    linear = all(d["power"]["net"][0] > d["linear"]["net"][0] for d in (prev, last))
    diff = current[0].astype(int) - baseline
    groups = np.stack([diff[:, index[h == j]].sum(1) for j in range(3)])
    cv.equal(groups.sum(0), diff.sum(1))
    advance = ok and metrics and linear and mistakes[0].sum() < common.sum()
    return dict(
        protocol="a9f3e6d6",
        cases=np.bincount(h).tolist(),
        methods=NAMES,
        by_planet=["Earth", "Mars", "Europa"],
        net_by_planet=groups.tolist(),
        powers=np.round(powers, 6).tolist(),
        correct=current.sum(2).tolist(),
        common_wrong=mistakes.sum(1).tolist(),
        recovered=(common & ~mistakes).sum(1).tolist(),
        introduced=(~common & mistakes).sum(1).tolist(),
        previous=prev,
        sixfold=last,
        order=["mean", "lower", "upper"],
        advance=bool(advance),
        limits="All panels reuse development labels. Missing bills keep their previous probabilities. The Europa price prior uses no deck-sequence update.",
    )


def run():
    x, y, g, ids, base = cv.at.inputs()
    result = forecasts(*design(x, g, ids), y, g, ids, base)
    ref = cn.combine(x, y, g, ids, base)[0]
    report = evaluate(*result[:3], ref, y, g, result[-1])
    print(report["correct"], report["net_by_planet"], report["common_wrong"], report["advance"])
    (cv.REPORT / "spending_power.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
