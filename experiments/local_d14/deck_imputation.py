"""Integrate the Dirichlet allocation likelihood over rounding error and condition on deck."""

import json
import numpy as np
from scipy.special import betainc, expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import (
    booking3,
    joint_prices,
    late_transfer,
    missing_share,
    signed_tariff,
    sleep_propensity,
)
from experiments.local_d14.roster_contrasts import REPORT

SEED = 20270131
NAMES = ("deck", "pooled", "wide", "previous")
HOME = ("Earth", "Mars", "Europa")


def weights(v, deck, groups, service, alpha, t, q):
    # Every entry of the hidden column is removed before calculating any query subtotal.
    b, sd = joint_prices.amounts(v[t], alpha, True)
    rows = np.arange(len(q))
    missing = service[q]
    a = alpha[missing, None]
    observed = v[q].copy()
    observed[rows, missing] = 0.0
    mask = a[:, 0] / (1 + a[:, 0])
    s, sigma = joint_prices.amounts(observed, alpha, True)
    s -= mask
    noise = sigma**2 - a[:, 0] / ((a[:, 0] + 2) * (1 + a[:, 0]) ** 2)
    h = np.sqrt(3 * (noise[:, None] + sd**2))
    gap = b - s[:, None]
    raw = v[t].sum(1) + 0.5 * (v[t] > 0).sum(1)
    subtotal = observed.sum(1) + 0.5 * (observed > 0).sum(1)
    assert (subtotal > 0).all() and (raw > 0).all()
    wide = np.maximum(1.0, subtotal * 0.01)[:, None]

    def old_cdf(width):
        return betainc(a, alpha.sum() - a, (1 - (subtotal[:, None] + width) / raw).clip(0, 1))

    old = old_cdf(-wide) - old_cdf(wide)
    different = groups[t] != groups[q, None]
    same = (deck[t] == deck[q, None]) & (deck[q, None] != "?") & different
    hits = same.sum(1, keepdims=True)
    ratio = same * different.sum(1, keepdims=True) / np.maximum(1, hits)
    prior = np.where(hits > 0, 0.2 + 0.8 * ratio, 1)

    def marginal(width):
        upper = np.maximum(gap + width, 0) ** a
        lower = np.maximum(gap - width, 0) ** a
        return different * (upper - lower) / (2 * width) * b ** (1 - alpha.sum())

    narrow = marginal(h)
    return [narrow * prior, narrow, marginal(wide) * prior, old * different], [(s, b)] * 3 + [(subtotal, raw)]


def estimate(data, g, deck, bank, q, service):
    fees, home, complete, _, _ = data
    assert complete[bank].all()
    out = np.zeros((2, len(NAMES), len(q)))
    for h, alpha in enumerate(missing_share.ALPHA):
        t = bank[home[bank] == h]
        idx = np.flatnonzero(home[q] == h)
        for k in range(0, len(idx), 96):
            loc = idx[k : k + 96]
            W, amounts = weights(fees, deck, g, service, alpha, t, q[loc])
            for j, (weight, (subtotal, total)) in enumerate(zip(W, amounts, strict=True)):
                order = np.argsort(total, kind="stable")
                dist = np.cumsum(weight[:, order], axis=1)
                end = dist[:, -1]
                price = total[order[(dist >= end[:, None] / 2).argmax(1)]]
                gap = np.maximum(price - subtotal, 0) * (end > 0)
                out[0, j, loc] = gap
                out[1, j, loc] = gap / price
    return out


def masked(data, g, deck):
    fees, home, complete, _, _ = data
    orders, idx = np.unique(g, return_inverse=True)
    fold = (np.random.default_rng(SEED).permutation(len(orders)) % 5)[idx]
    total = fees.sum(1)
    output = []
    for k in range(5):
        bank = np.flatnonzero(complete & (fold != k))
        for item in range(5):
            q = np.flatnonzero(complete & (fold == k) & (total > fees[:, item]))
            assert not np.intersect1d(g[bank], g[q]).size
            value, share = estimate(data, g, deck, bank, q, np.full(len(g), item, int))
            amount = fees[q, item]
            metrics = np.stack(
                (abs(share - amount / total[q]), abs(value - amount), (value > 250) == (amount > 250))
            )
            output.append((home[q], metrics))
        print("masked fold", k, flush=True)
    code = np.concatenate([r[0] for r in output])
    records = np.concatenate([r[1] for r in output], axis=2)
    results = {}
    for j, key in enumerate((*HOME, "all")):
        keep = code == j if j < 3 else code >= 0
        shares, cost, correct = records[:, :, keep]
        results[key] = dict(
            rows=int(keep.sum()),
            share_mae=shares.mean(1).round(6).tolist(),
            amount_mae=cost.mean(1).round(3).tolist(),
            correct_above_250=correct.sum(1).astype(int).tolist(),
        )
        print(key, results[key], flush=True)
    return results


def panel(key, x, y, g, ids, charges):
    f, p, _ = late_transfer.inputs(key, ids, g, len(y))
    est = np.tile(p, (3, 1))
    for k, (t, q, teacher) in enumerate(signed_tariff.teachers(key, x, y, g, ids, f)):
        np.testing.assert_array_equal(t, np.flatnonzero(f != k))
        np.testing.assert_array_equal(q, np.flatnonzero(f == k))
        assert not np.intersect1d(g[t], g[q]).size
        z = charges(t)
        a = z[:, t]
        coef = (a @ (y[t] - teacher)) / (8 + (a * a) @ (teacher * (1 - teacher)))
        delta = z[:, q] * coef[:, None]
        change = delta[:3] - delta[3]
        est[:, q] = np.where(change == 0, p[q], expit(logit(p[q]) + change))
    return p, est


def run():
    x, y, g, ids = booking3.load_manifest()
    data = missing_share.inputs(x, g)
    deck = x.Deck.fillna("?").to_numpy()
    results = masked(data, g, deck)
    _, _, complete, target, service = data
    i = np.flatnonzero(target)
    old = missing_share.likelihood(data, g)
    sign = np.where(np.isin(service[i], [1, 2]), 1.0, -1.0)

    def charges(train):
        pool = np.zeros(len(g), bool)
        pool[train] = True
        bank = np.flatnonzero(complete & pool)
        z = np.zeros((4, len(g)))
        z[:, i] = estimate(data, g, deck, bank, i, service)[1] * sign
        np.testing.assert_allclose(z[3], missing_share.infer(old, pool), atol=1.0e-12, rtol=0)
        return z

    parts = [panel(k, x, y, g, ids, charges) for k in late_transfer.PANELS]
    transfer, ok = sleep_propensity.assess(y, g, parts, NAMES[:3])
    score = results["all"]["share_mae"]
    report = dict(
        protocol="b142ee5d",
        panels=late_transfer.PANELS,
        order=["mean", "lower", "upper"],
        names=NAMES,
        masked=results,
        transfer=transfer,
        advance=bool(ok and score[0] < score[-1]),
        limits="Several masks may share the same passenger. The masking study evaluates imputation only. Transport estimates use only other outer-training bank orders and share development outcomes.",
    )
    (REPORT / "deck_imputation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
