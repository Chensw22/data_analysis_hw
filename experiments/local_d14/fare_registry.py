"""Marginalize missing registration fields when evaluating an otherwise complete bill."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.booking_surname_origin_d05.graph import graph
from experiments.local_d14 import deck_calibration as dc, deck_regional as dr, peer_prices as pp
from experiments.local_d14.deck_calibration import d, at, up, REPORT
from experiments.local_d14.roster_contrasts import FEES, sha256

pt = pp.pt
ap = pt.ap
ARMS = ("half", "full", "price", "unregistered")


def distribution(h, g, L, w, a, r, fold):
    tab = pt.port_lattice.counts()
    support, prior = pt.catalog(h, tab, "paired")
    peak = ap.PEAK[h]
    fixed = (a >= 0) & (r >= 0)
    density = np.full((len(g), 2, 3, 3), np.nan)
    freq = np.full((len(g), 3, 3), np.nan)
    state_prior = np.empty((len(g), 2))
    for k in range(4):
        t = np.where(fixed & (fold != k))[0]
        q = np.where(fold == k)[0]
        assert not np.intersect1d(g[t], g[q]).size
        known = L[t] - ap.AGE[h, a[t]] - ap.ROUTE[h, r[t]]
        count = 1 + np.bincount(3 * a[t] + r[t], minlength=9)
        freq[q] = count.reshape(3, 3) / count.sum()
        K = pt.densities(known, np.hypot(w[t], 0.15), peak, support, prior)
        theta, mix = pt.fit(K, prior, np.arange(len(t)))
        state_prior[q] = [1 - mix, mix]
        # Each query hypothesis uses the same reference bank. No query joins a price count.
        i = np.r_[t, q]
        active = np.arange(len(i)) < len(t)
        for j in range(3):
            for z in range(3):
                curve = np.r_[known, L[q] - ap.AGE[h, j] - ap.ROUTE[h, z]]
                kernels = pp.kernels(g[i], curve, w[i], peak)
                cat = np.array(
                    [m @ theta for m in pt.densities(curve, np.hypot(w[i], 0.15), peak, support, prior)]
                )
                rate = pp.densities(g[i], curve, peak, kernels, cat, mix, active, 0.5)
                density[q, :, j, z] = rate[:, ~active].T
    assert np.isfinite(density).all() and np.all(density > 0)
    return density, freq, state_prior


def masked(density, freq, a, r):
    result = {}
    idx = np.flatnonzero((a >= 0) & (r >= 0))
    weighted = freq * density.sum(1)
    for name, target, condition in [("age", a, r), ("route", r, a)]:

        def metrics(values):
            grid = values if name == "route" else values.swapaxes(1, 2)
            u = grid[idx, condition[idx]]
            p = u / u.sum(1, keepdims=True)
            return dict(
                n=len(idx),
                correct=int((p.argmax(1) == target[idx]).sum()),
                ll=round(float(np.log(p[np.arange(len(idx)), target[idx]]).sum()), 5),
            )

        result[name] = dict(base=metrics(freq), price=metrics(weighted))
    return result


def track(h, x, i, L, weight, settings):
    deck = x.Deck.fillna("?").to_numpy()[i]
    levels = np.array(list(("EFG", "DEF")[h]))
    obs = (deck[:, None] == levels).astype(float)
    known = deck != "?"
    up.equal(obs.sum(1), known.astype(float))
    prior = obs[known].mean(0)
    eps = settings["error"]
    measured = (1 - eps) * obs + eps * (obs @ prior)[:, None]
    measured[~known] = 1
    order, gap = d.sq.sequence(np.zeros(len(i)), L)
    keep = np.exp(-gap / settings["width"])
    v = weight[order]
    posterior = weight.copy()
    posterior[order] = d.track(prior, measured[order], keep, 1 - v, v)[1]
    np.testing.assert_allclose(posterior[~known], weight[~known], rtol=0, atol=1e-9)
    return posterior


def signals(x, g, ids):
    assert "Transported" not in x
    linked = graph()
    up.equal(ids, linked[0])
    orders, idx = np.unique(g, return_inverse=True)
    fold = (np.random.default_rng(pt.SEED).permutation(len(orders)) % 4)[idx]
    costs = x[FEES].to_numpy(float)
    age = np.where(x.Age.isna(), -1, np.digitize(x.Age, [18, 25]))
    route = (
        x.Destination.map({"55 Cancri e": 0, "PSO J318.5-22": 1, "TRAPPIST-1e": 2}).fillna(-1).to_numpy(int)
    )
    params = json.loads((REPORT / "deck_fit.json").read_text())["settings"]
    reports = {}
    raw = np.full((3, len(g)), np.nan)
    for h, home in enumerate((0, 2)):
        i = np.where((linked[-2] == home) & (costs.sum(1) > 0))[0]
        alpha = ap.joint_prices.missing_share.ALPHA[h]
        b, s = ap.joint_prices.amounts(costs[i], alpha, True)
        L, w = 1000 * np.log(b), 1000 * s / b
        a, r = age[i], route[i]
        density, freq, state_prior = distribution(h, g[i], L, w, a, r, fold[i])
        diag = masked(density * state_prior[:, :, None, None], freq, a, r)
        print(ap.HOME[h], diag, flush=True)
        reports[ap.HOME[h]] = diag
        grid = np.arange(3)
        match = ((a[:, None] < 0) | (a[:, None] == grid))[:, :, None] & (
            (r[:, None] < 0) | (r[:, None] == grid)
        )[:, None, :]
        spec = params[h]

        def estimates(mask):
            # The state prior from fitting the catalogue is replaced by the calibrated odds.
            mix = density * freq[:, None] * mask[:, None]
            both = mix.sum((2, 3))
            ratio = np.log(both[:, 1] / both[:, 0])
            w = expit(logit((0.10, 0.05)[h]) + spec["bias"] + spec["scale"] * ratio)
            return w, track(h, x, i, L, w, spec)

        raw[1, i], raw[0, i] = estimates(match)
        raw[2, i] = estimates(np.ones_like(match))[1]
    return raw, reports


def follow(x, y, g, ids, base, raw):
    assert sha256(dr.PATH) == json.loads((REPORT / "deck_regional.json").read_text())["sha256"]
    with np.load(dr.PATH) as z:
        up.equal(z["ids"], ids)
        old = z["columns"][:, 1]
    complete = np.isfinite(old)
    ask = np.isfinite(raw).all(0) & ~complete
    assert not (complete & ~np.isfinite(raw[0])).any()
    n = len(y)
    i = np.where(ask[:n])[0]
    assert len(i) == 302 and ask[n:].sum() == 153 and complete[:n].sum() == 3200
    original = np.nan_to_num(old - np.sqrt(0.1))

    def apply(t, teacher, target, rows, p):
        coef = dc.train(original[None], t, target, teacher)[0]
        post, price, unregistered = np.sqrt(raw[:, rows]) - np.sqrt(0.1)
        v = coef * np.array([0.5 * post, post, 0.5 * price, 0.5 * unregistered])
        return expit(logit(p) + v)

    parts = []
    for key, p in zip(up.PANELS, base, strict=True):
        out = np.tile(p, (len(ARMS), 1))
        for t, q, teacher in at.blocks(x, y, g, ids, key):
            j = q[ask[q]]
            out[:, j] = apply(t, teacher, y[t], j, p[j])
        parts.append((p[i], out[:, i]))
    results, ok = up.sleep_propensity.assess(y[i], g[i], parts, ARMS)
    for key in results:
        print(key, np.subtract(results[key]["fixed"], results[key]["harmed"]))
    names, scored = up.late_stable.scored()
    up.equal(ids[n:], names)
    j = np.where(ask[n:])[0]
    t, q, tr = next(at.signed_tariff.latent_price.inner(g, n, ids, "full"))
    up.equal(t, np.arange(n))
    up.equal(q, np.arange(n, len(ids)))
    with np.load(up.CACHE / "upward_prices.npz") as f:
        p = f["aligned"][n:][j]

    def changes(p):
        return (apply(t, tr, y, j + n, p) >= 0.5) != (p >= 0.5)

    moved = changes(p)
    other = changes(scored[j])
    return dict(
        n=len(i),
        test=len(j),
        results=results,
        order=["mean", "lower", "upper"],
        panels=up.PANELS,
        test_changes=dict(
            local=moved.sum(1).tolist(), scored=other.sum(1).tolist(), both=(moved & other).sum(1).tolist()
        ),
        advance=bool(ok),
        limits="Repeated development outcomes. The prior origin graph and all bills use only visible data.",
    )


def run():
    x, y, g, ids, base = at.inputs()
    raw, diag = signals(x, g, ids)

    def total(task, method, metric):
        return sum(v[task][method][metric] for v in diag.values())

    ok = all(total(k, "price", m) > total(k, "base", m) for k in ("age", "route") for m in ("correct", "ll"))
    report = dict(protocol="cbbf9457", seed=pt.SEED, masked=diag, pass_mask=ok)
    if ok:
        report["evaluation"] = follow(x, y, g, ids, base, raw)
    (REPORT / "fare_registry.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
