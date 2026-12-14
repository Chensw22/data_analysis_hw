"""Evaluate price evidence by integrating all five item-wise rounding intervals."""

import json
import numpy as np
from numba import njit
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import deck_slopes, peer_prices as pp
from experiments.local_d14.deck_slopes import REPORT, d, up
from experiments.local_d14.roster_contrasts import FEES

pt = pp.pt
ap = pt.ap
NAMES = ("convolution", "extra", "narrow", "normal")
STEP = 48


def fractional(v, alpha, steps=STEP):
    # Integrate the t^(alpha-1) law on each cell without subtracting nearly equal powers.
    x = v[:, :, None] + np.arange(steps, dtype=float) / steps
    a = alpha[None, :, None]
    safe = np.where(x == 0, 1.0, x)
    loggap = np.log1p(1 / (steps * safe))
    dif = np.expm1(a * loggap)
    mass = np.where(x == 0, steps ** (-a), safe**a * dif)
    mass /= mass.sum(2, keepdims=True)
    right = steps * safe * (a / (1 + a) * np.expm1((a + 1) * loggap) / dif - 1.0)
    right = np.where(x == 0, a / (1 + a), right)
    assert right.min() >= 0 and right.max() <= 1
    parts = np.zeros((*v.shape, steps + 1))
    parts[:, :, :-1] = mass * (1 - right)
    parts[:, :, 1:] += mass * right
    return parts


def mixture(v, alpha):
    parts = fractional(v, alpha)
    size = 5 * STEP + 1
    freq = np.fft.rfft(parts, n=256, axis=2).prod(axis=1)
    prob = np.fft.irfft(freq, n=256, axis=1)[:, :size]
    assert prob.min() > -1.0e-12
    price = v.sum(1)[:, None] + np.arange(size) / STEP
    weight = prob.clip(min=0) * price ** (-alpha.sum())
    return price, weight / weight.sum(1, keepdims=True)


@njit
def integrate(i, j, support, z, w, s):
    out = np.empty(len(i))
    for e in range(len(i)):
        score = 0.0
        row = i[e]
        center = support[j[e]]
        for col in range(z.shape[1]):
            delta = (z[row, col] - center) / s[row]
            if abs(delta) <= 8.0:
                score += w[row, col] * np.exp(-0.5 * delta * delta)
        out[e] = score / s[row]
    return out


def likelihood(price, w, offset, peak, support, prior, extra):
    z = 1000 * np.log(price) - offset[:, None]
    sigma = np.hypot(0.15, extra * 1000 / (price * w).sum(1))
    mu = np.average(support, weights=prior[:-1])
    broad = np.sum(w * np.exp(-0.5 * ((z - mu) / 700) ** 2), axis=1) / 700

    def kernel(u):
        lo = np.searchsorted(support, u[:, 0] - 8 * sigma)
        hi = np.searchsorted(support, u[:, -1] + 8 * sigma, "right")
        n = hi - lo
        i = np.repeat(np.arange(len(n)), n)
        j = np.arange(n.sum()) + np.repeat(hi - n.cumsum(), n)
        vals = integrate(i, j, support, u, w, sigma)
        matrix = csr_matrix((vals, (i, j)), shape=(len(n), len(support)))
        matrix.eliminate_zeros()
        return hstack((matrix, broad[:, None]), format="csr") / np.sqrt(2 * np.pi)

    return kernel(z), kernel(z - peak)


def inputs(x, g):
    orders, idx = np.unique(g, return_inverse=True)
    fold = (np.random.default_rng(pt.SEED).permutation(len(orders)) % 4)[idx]
    tab = pt.port_lattice.counts()
    old = json.loads((REPORT / "peer_prices.json").read_text())
    ratios = np.full((len(NAMES), len(g)), np.nan)
    details = {}
    totals = np.zeros((len(NAMES), 2))
    for h, i, L, s, a, r, _ in ap.inputs(x, g):
        planet = ap.HOME[h]
        offset = ap.AGE[h, a] + ap.ROUTE[h, r]
        z = L - offset
        peak = ap.PEAK[h]
        support, prior = pt.catalog(h, tab, "paired")
        v = x[FEES].to_numpy(float)[i]
        alpha = ap.joint_prices.missing_share.ALPHA[h]
        price, weights = mixture(v, alpha)
        other = pp.kernels(g[i], z, s, peak)
        report = {}
        for j, mode in enumerate(NAMES):
            if j < 2:
                K = likelihood(price, weights, offset, peak, support, prior, 0.2 * j)
            else:
                var = s * s - (0.2 * 1000 / np.exp(L / 1000)) ** 2 * (j == 2)
                K = pt.densities(z, np.sqrt(var + 0.15**2), peak, support, prior)
            ll = np.empty((4, 2))
            for k in range(4):
                active = fold[i] != k
                t = np.flatnonzero(active)
                q = np.flatnonzero(~active)
                assert not np.intersect1d(g[i[t]], g[i[q]]).size
                theta, mix = pt.fit(K, prior, t)
                cat = np.array([m @ theta for m in K])
                combined = pp.densities(g[i], z, peak, other, cat, mix, active, 0.5)
                for col, m in enumerate((cat, combined)):
                    ll[k, col] = np.log((1 - mix) * m[0, q] + mix * m[1, q]).sum()
                ratios[j, i[q]] = np.log(combined[1, q] / combined[0, q])
            totals[j] += ll.sum(0)
            report[mode] = ll.round(4).tolist()
            if mode == "normal":
                for j0, name in enumerate(("catalogue", "combined")):
                    up.equal(ll[:, j0].round(4), old["by_fold_log_density"][planet][name])
        details[planet] = report
        print(planet, np.array(list(report.values())).sum(1).round(3), flush=True)
    assert (np.isfinite(ratios).sum(1) == 6456).all()
    gain = totals - totals[-1]
    print("gain", gain.round(4), flush=True)
    return ratios, details, gain


def transport(x, y, g, ids, base, ratios):
    rows, old, ctx, ref = deck_slopes.setup(x, g)
    X, Z, U, Q = old
    np.testing.assert_allclose(Q, ratios[-1, rows], atol=1.0e-10, rtol=0)
    raw = ratios[0, rows]
    data = X, np.c_[Z[:, :31], 0.5 * Z[:, :3] * raw[:, None]], U, raw
    banks = list(d.layouts(x, g, rows))
    settings = d.calibrate(banks, data)
    new = d.context(banks, len(rows), settings)
    up.equal(ctx[0], new[0])
    n = len(y)
    i = rows[rows < n]
    pos = np.setdiff1d(np.arange(len(i)), ctx[0])
    target = i[pos]
    assert len(target) == ref["n"]
    counts, parts, direct = [], [], []
    for j, (key, p) in enumerate(zip(up.PANELS, base, strict=True)):
        fold = up.late_transfer.inputs(key, ids, g, n)[0][i]
        pred = np.full((2, len(i)), np.nan)
        for k in np.unique(fold):
            t, q = np.where(fold != k)[0], np.where(fold == k)[0]
            assert not np.intersect1d(g[i[t]], g[i[q]]).size
            for index, (arr, context) in enumerate(((old, ctx), (data, new))):
                init = d.ps.coefficients(arr, t, y[i[t]], "conditional")[0]
                pred[index, q] = d.train_track(arr, context, t, q, y[i[t]], init)
        assert np.isfinite(pred).all()
        counts.append(((pred[:, pos] >= 0.5) == y[target]).sum(1).tolist())
        assert counts[-1][0] == ref["correct"][j][2]
        print(key, counts[-1], flush=True)
        direct.append((pred[0, pos], pred[1:, pos]))
        out = np.tile(p, (2, 1))
        delta = np.diff(logit(pred[:, pos].clip(1.0e-9, 1.0 - 1.0e-9)), axis=0)
        out[:, target] = expit(logit(p[target]) + np.array([[0.5], [1.0]]) * delta)
        parts.append((p, out))
    score = up.sleep_propensity.assess
    native, _ = score(y[target], g[target], direct, ("new",))
    full, ok = score(y, g, parts, ("half", "full"))
    t = np.arange(len(i))
    q = np.setdiff1d(np.arange(len(i), len(rows)), ctx[0])
    assert len(q) == 1598 and not np.intersect1d(g[i], g[rows[q]]).size
    idx = rows[q] - n
    pair = []
    for arr, context in ((old, ctx), (data, new)):
        init = d.ps.coefficients(arr, t, y[i], "conditional")[0]
        pair.append(d.train_track(arr, context, t, q, y[i], init))
    a, b = np.clip(pair, 1.0e-9, 1.0 - 1.0e-9)
    shift = 0.5 * (logit(b) - logit(a))
    names, best = up.late_stable.scored()
    up.equal(ids[n:], names)
    with np.load(up.CACHE / "upward_prices.npz") as z:
        up.equal(ids, z["ids"])
        local = z["aligned"][n:]

    def changed(p):
        prior = p[idx]
        new = expit(logit(prior) + shift)
        odds = prior / (1 - prior) * np.sqrt((b * (1 - a)) / (a * (1 - b)))
        up.equal(new >= 0.5, odds >= 1.0)
        return (prior >= 0.5) != (new >= 0.5)

    u, v = changed(local), changed(best)
    changes = dict(n=len(q), local=int(u.sum()), scored=int(v.sum()), both=int((u & v).sum()))
    print(changes)
    return dict(
        test_changes=changes,
        panels=up.PANELS,
        n=len(target),
        order=["mean", "lower", "upper"],
        settings=settings,
        correct_old_new=counts,
        native=native,
        transfer=full,
        advance=bool(ok and all(native["new"][k][0] > 0 for k in ("net", "log_gain"))),
    )


def run():
    x, y, g, ids, base = d.sq.age_transfer.inputs()
    ratios, details, gain = inputs(x, g)
    report = dict(
        protocol="7ca90c5b",
        seed=pt.SEED,
        steps=STEP,
        arms=NAMES,
        columns=["catalogue", "combined"],
        log_density_gain=gain.round(5).tolist(),
        by_fold=details,
        passed=bool((gain[0] > 0).all()),
        limits="Conditional densities compare rounding models on the same bills. Training labels have informed earlier design decisions.",
    )
    if report["passed"]:
        report["transport"] = transport(x, y, g, ids, base, ratios)
    (REPORT / "fare_convolution.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
