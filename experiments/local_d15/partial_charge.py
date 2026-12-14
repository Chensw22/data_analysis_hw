"""Average two-state response probabilities over the possible value of an unobserved charge."""

import json
import numpy as np
from scipy.special import ndtr, expit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import deck_imputation as di
from experiments.local_d15 import linear_location as lin

ARMS = ("context", "deck", "median", "half")


def inputs(x, g):
    assert "Transported" not in x
    fees, home, full, masked, service = di.missing_share.inputs(x, g)
    known = x[["HomePlanet", "Deck", "Age", "Destination"]].notna().all(axis=1).to_numpy() & (home < 2)
    bands = np.digitize(x.Age.to_numpy(float), [18, 25])
    route = x.Destination.fillna("?").to_numpy()
    deck = x.Deck.fillna("?").to_numpy()
    return (
        (fees, home, g, deck, bands, route),
        np.flatnonzero(full & known),
        np.flatnonzero(masked & known),
        service,
    )


def distribution(data, t, q, item):
    fees, home, g, deck, age, route = data
    same_home = home[t[0]]
    assert (home[t] == same_home).all() and (home[q] == same_home).all()
    alpha = di.missing_share.ALPHA[same_home]
    a = alpha[item, None]
    total, sd = di.joint_prices.amounts(fees[t], alpha, True)
    hidden = fees[q].copy()
    hidden[np.arange(len(q)), item] = 0
    subtotal, noise = di.joint_prices.amounts(hidden, alpha, True)
    subtotal = subtotal[:, None] - a / (1 + a)
    variance = noise[:, None] ** 2 - a / ((a + 2) * (a + 1) ** 2)
    width = np.sqrt(3 * (variance + sd**2))
    gap = total - subtotal
    hi = np.maximum(gap + width, 0)
    lo = np.maximum(gap - width, 0)
    mass = hi**a - lo**a
    mean = a / (a + 1) * (hi ** (a + 1) - lo ** (a + 1)) / np.where(mass > 0, mass, 1.0)
    cost = np.maximum(0, mean - 0.5)
    likelihood = mass / (2 * width) * total ** (1 - alpha.sum())
    different = g[t] != g[q, None]
    same = different & (deck[t] == deck[q, None])
    exact = same & (age[t] == age[q, None]) & (route[t] == route[q, None])
    count = same.sum(1, keepdims=True)
    pooled = different / different.sum(1, keepdims=True)
    prior = np.where(count > 0, 0.8 * same / np.maximum(count, 1) + 0.2 * pooled, pooled)
    weights = np.stack([32 * prior + exact, prior]) * likelihood
    sums = weights.sum(-1, keepdims=True)
    weights /= np.where(sums > 0, sums, 1.0)
    assert not weights[:, ~different].any()
    order = total.argsort()
    mid = order[(np.cumsum(weights[:, :, order], axis=2) >= 0.5).argmax(2)]
    tail = (hi**a - np.minimum(hi, np.maximum(251, lo)) ** a) / np.where(mass > 0, mass, 1.0)
    return weights, mid, cost, tail, total


def masking(data, bank):
    fees, home, g, *_ = data
    groups, ids = np.unique(g, return_inverse=True)
    f = (np.random.default_rng(di.SEED).permutation(len(groups)) % 5)[ids]
    total = fees.sum(1)
    output = {}
    for h in range(2):
        active = bank[home[bank] == h]
        estimates = []
        for k in range(5):
            t = active[f[active] != k]
            rows = active[f[active] == k]
            query, item = np.where(total[rows, None] > fees[rows])
            for j in range(0, len(query), 64):
                q = rows[query[j : j + 64]]
                m = item[j : j + 64]
                w, idx, _, tail, bill = distribution(data, t, q, m)
                actual = fees[q, m]
                hidden = fees[q].copy()
                hidden[np.arange(len(q)), m] = 0
                a = di.missing_share.ALPHA[h]
                observed = di.joint_prices.amounts(hidden, a, True)[0] - a[m] / (1 + a[m])
                share = np.maximum(0, 1 - observed / bill[idx]) * (w.sum(2) > 0)
                prob = (w * tail).sum(2)
                estimates.append(
                    np.stack([abs(share - actual / total[q]), (prob - (actual > 250)) ** 2, w.sum(2) == 0])
                )
        output[di.HOME[h]] = np.concatenate(estimates, axis=2)
    output["all"] = np.concatenate(list(output.values()), axis=2)
    result = {}
    for h, m in output.items():
        result[h] = dict(
            n=m.shape[-1],
            share_mae=m[0].mean(1).tolist(),
            brier_250=m[1].mean(1).tolist(),
            outside=m[2].sum(1).astype(int).tolist(),
        )
        print(h, result[h], flush=True)
    return result


def partial_design(x, g, data, pay, rows, service):
    fees, home, *_ = data
    reg, space, _, _ = lin.registration(x, g)
    context = np.c_[0.7 * reg[rows], 0.7 * (home[rows] == 1)]
    paid = np.c_[reg[rows], 0.6 * (home[rows] == 1), 3 * fees[rows] / 1000]
    donors = []
    for h in range(2):
        t, q = np.flatnonzero(home[pay] == h), np.flatnonzero(home[rows] == h)
        w, median, cost, _, _ = distribution(data, pay[t], rows[q], service[rows[q]])
        donors.append((t, q, w, median[0], cost))
    return paid, space[rows], context, service[rows], donors


def predict(params, arrays, held, design, ask, fallback):
    b, d, e, gap = params
    paid, space, context, service, donors = design
    A, _, R, _, Z, V = arrays
    lo = A[held] @ b + R[held] @ d
    gate = expit(V[held] + Z[held] @ e)
    known = (1 - gate) * ndtr(lo) + gate * ndtr(lo + 3 * gap[0])
    lower = paid @ b + space @ d
    # Only the lookup columns describe the candidate total, including any new tariff terms.
    split = context.shape[1]
    lookup = V + Z[:, split:] @ e[split:]
    query = context @ e[:split]
    out = np.full((3, len(ask)), np.nan)
    for donor, q, w, m, cost in donors:
        sel = ask[q]
        j = q[sel]
        shift = 3 * b[-5:][service[j]] / 1000
        eta = lower[j, None] + shift[:, None] * cost[sel]
        prob = expit(query[j, None] + lookup[donor])
        grid = (1 - prob) * ndtr(eta) + prob * ndtr(eta + 3 * gap[0])
        avg = np.einsum("ijk,jk->ij", w[:, sel], grid)
        point = grid[np.arange(len(j)), m[sel]]
        valid = w[0, sel].sum(1) > 0
        out[:, j] = np.where(valid, np.vstack([avg, point]), fallback[j])
    return known, out[:, ask]


def forecasts(x, g, ids, y, base, data, bank, rows, service):
    pay, _, arrays = lin.design(x, g, ids)
    lin.cv.equal(bank, pay)
    design = partial_design(x, g, data, pay, rows, service)
    unsupported = sum(int((w[0].sum(1) == 0).sum()) for _, _, w, _, _ in design[-1])
    full = np.flatnonzero(pay < len(y))
    parts = []
    joint = []
    totals = {}
    reference = json.loads((lin.cv.REPORT / "state_variance.json").read_text())["totals"]
    blank = np.empty(0, int)
    for key, f, p in lin.panels(y, g, ids, base):
        out = np.full((3, len(rows)), np.nan)
        all_known = np.full(len(full), np.nan)
        for k in np.unique(f):
            t = full[f[pay[full]] != k]
            held = full[f[pay[full]] == k]
            ask = f[rows] == k
            assert not np.intersect1d(g[pay[t]], g[np.r_[pay[held], rows[ask]]]).size
            params = lin.coefficients(t, blank, arrays, y[pay[t]], blank, "separate")
            all_known[held], out[:, ask] = predict(params, arrays, held, design, ask, p[rows])
        assert np.isfinite(out).all() and np.isfinite(all_known).all()
        before = p[rows]
        mix = np.vstack([0.75 * before + 0.25 * out, 0.5 * (before + out[0])])
        parts.append((before, mix))
        combined = p.copy()
        combined[pay[full]] = 0.75 * p[pay[full]] + 0.25 * all_known
        origin = int(((combined >= 0.5) == y).sum())
        assert origin == reference[key]["correct"][2]
        combined[rows] = mix[0]
        joint.append((p, combined[None]))
        totals[key] = dict(
            complete_only=origin,
            both=int(((combined >= 0.5) == y).sum()),
            observed=int(((before >= 0.5) == y[rows]).sum()),
            native=(((out >= 0.5) == y[rows]).sum(1)).tolist(),
        )
        print(key, totals[key], flush=True)
    return parts, totals, joint, unsupported


def run():
    x, y, g, ids = di.booking3.load_manifest()
    data, bank, rows, service = inputs(x, g)
    mask = masking(data, bank)
    query = rows[rows < len(y)]
    assert len(query) == 368 and len(rows) == 558
    _, yy, gg, ii, base = lin.cv.at.inputs()
    for a, b in ((y, yy), (g, gg), (ids, ii)):
        lin.cv.equal(a, b)
    parts, totals, joint, unsupported = forecasts(x, g, ids, y, base, data, bank, query, service)
    score = lin.cv.up.sleep_propensity.assess
    earlier, ok = score(y[query], g[query], parts[:-1], ARMS)
    last, _ = score(y[query], g[query], parts[-1:], ARMS)
    valid = all(mask["all"][s][0] < mask["all"][s][1] for s in ("share_mae", "brier_250"))
    old = np.stack([p >= 0.5 for p, _ in parts]) == y[query]
    new = np.stack([v[0] >= 0.5 for _, v in parts]) == y[query]
    advance = valid and ok and all(last["context"][m][0] > 0 for m in ("net", "log_gain"))
    result = dict(
        protocol="f801ce7b",
        train=len(query),
        test=len(rows) - len(query),
        totals=totals,
        outside=unsupported,
        combined=dict(
            previous=score(y, g, joint[:-1], ["joint"])[0]["joint"],
            sixfold=score(y, g, joint[-1:], ["joint"])[0]["joint"],
        ),
        masked_models=ARMS[:2],
        masked=mask,
        previous=earlier,
        sixfold=last,
        order=["mean", "lower", "upper"],
        original_wrong=int((~old.any(0)).sum()),
        remaining_wrong=int((~new.any(0)).sum()),
        fixed_every=int((~old.any(0) & new.all(0)).sum()),
        harmed_every=int((old.all(0) & ~new.any(0)).sum()),
        advance=bool(advance),
        limits="Overlapping development splits. Synthetic masking assesses bill recovery only. No target labels enter donor weights.",
    )
    (lin.cv.REPORT / "partial_charge.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
