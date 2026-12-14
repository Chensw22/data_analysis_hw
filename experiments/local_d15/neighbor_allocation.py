"""Measure whether proximity to particular services matters beyond the spending mix."""

from itertools import permutations
import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import nearby_services as ns, signed_tariff
from experiments.local_d15 import bill_structure as bs
from experiments.local_d15.linear_location import cv, panels

ARMS = ("split", "expected", "excess", "half")
SEED = 20270213


def allocation(x, data):
    assert "Transported" not in x
    deck, _, _, _, vr, balance = data
    fees = x[ns.FEES].to_numpy(float)
    earth = x.HomePlanet.eq("Earth").fillna(False).to_numpy(bool)
    active = earth & np.isin(deck, ["F", "G"]) & (np.nansum(fees, 1) > 0)
    observed = np.stack([vr, balance])
    mean = observed.copy()
    codes = np.isfinite(fees) @ (2 ** np.arange(5))
    groups = []
    for mask in np.unique(codes[active]):
        i = np.flatnonzero(active & (codes == mask))
        known = np.flatnonzero(np.isfinite(fees[i[0]]))
        allowed = list(permutations(known))
        order = np.tile(np.arange(5), (len(allowed), 1))
        order[:, known] = allowed
        amount = np.nan_to_num(fees[i])
        shopping = amount[:, order[:, 1]] + amount[:, order[:, 2]]
        states = np.stack(
            [amount[:, order[:, 4]] > 0, np.sign(2 * shopping - amount.sum(1)[:, None])]
        ).astype(np.int8)
        cv.equal(states[:, :, 0], observed[:, i])
        mean[:, i] = states.mean(2)
        groups.append((i, states))
    return observed, mean, groups


def layout(data, i):
    deck, side, pos, target, *_ = data
    plans = []
    for d, v in [("G", 0), ("F", 0), ("F", 1)]:
        pop = np.flatnonzero(deck == d)
        rows = np.flatnonzero(target & (deck == d))
        bank = pop[np.lexsort((pos[pop], side[pop]))]
        width = pos[pop].max() + ns.LIMIT + 1
        coordinate = pos + width * (side == "S")
        ref = coordinate[bank]
        assert np.all(np.diff(ref) >= 0)
        center = coordinate[rows]
        radius = ns.RADII[: ns.LIMIT, None]
        left = np.searchsorted(ref, center - radius)
        right = np.searchsorted(ref, center + radius, side="right")
        lo = np.searchsorted(ref, center)
        hi = np.searchsorted(ref, center, side="right")
        hit = np.flatnonzero(deck[i] == d)
        q = np.searchsorted(rows, i[hit])
        cv.equal(rows[q], i[hit])
        plans.append((v, bank, left, right, lo, hi, hit, q))
    return plans


def aggregate(values, plans, n):
    # values are (replicate, service statistic, passenger)
    out = np.zeros((len(values), len(plans), ns.LIMIT, n))
    for j, (v, bank, left, right, lo, hi, hit, q) in enumerate(plans):
        a = values[:, v, :][:, bank]
        s = np.pad(np.cumsum(a - a.mean(1, keepdims=True), axis=1), ((0, 0), (1, 0)))
        total = s[:, right] - s[:, left] - (s[:, hi] - s[:, lo])[:, None, :]
        z = (total - total.mean(2, keepdims=True)) / total.std(2, keepdims=True)
        out[:, j, :, :][:, :, hit] = np.clip(z[:, :, q], -2, 2)
    return out


def training(x, y, g, ids, base, i):
    cell = cv.at.profiles(x, g)[0]
    digest = cv.up.ar.tables(x, g)[1]
    pooled = cv.up.pooled_states.design(x, g)
    residual = []
    info = []
    query = []
    start = []
    gate = []
    prior = []
    for name, f, p in panels(y, g, ids, base):
        food, rank, raw, price = bs.price_parts(name, f, x, y, g, ids, cell, digest, pooled)
        eligible = np.maximum.reduce([raw[0], raw[1], rank]) < 0.5
        price = np.where(eligible, price, np.nan)
        np.testing.assert_allclose(
            np.where((food < 0.5) & np.isfinite(price), price, food), p, atol=1e-10, rtol=0
        )
        start.append(logit(food[i]))
        gate.append(price[i])
        prior.append(p[i])
        query.append(f[i] + len(residual))
        key = "new" if name == "sixfold" else name
        for k, (t, q, teacher) in enumerate(signed_tariff.teachers(key, x, y, g, ids, f)):
            cv.equal(t, np.flatnonzero(f != k))
            cv.equal(q, np.flatnonzero(f == k))
            assert not np.intersect1d(g[t], g[q]).size
            active = f[i] != k
            ref = teacher[np.searchsorted(t, i[active])]
            a, w = np.zeros((2, len(i)))
            a[active] = y[i[active]] - ref
            w[active] = ref * (1 - ref)
            residual.append(a)
            info.append(w)
        print(name, len(residual), flush=True)
    return (
        (np.stack(residual), np.stack(info), np.stack(query)),
        np.stack(start),
        np.stack(gate),
        np.stack(prior),
    )


def estimate(z, training):
    residual, info, index = training
    grad = z @ residual.T
    denom = ns.PENALTY + (z * z) @ info.T
    best = (grad**2 / denom).argmax(2)
    coeff = np.take_along_axis(grad / denom, best[:, :, None, :], axis=2)[:, :, 0, :]
    batch = np.arange(len(z))[:, None, None, None]
    col = np.arange(3)[None, :, None, None]
    value = z[batch, col, best[:, :, index], np.arange(z.shape[-1])]
    return (value * coeff[:, :, index]).sum(1), best


def apply(eta, gate, delta):
    p = expit(eta + delta)
    return np.where((p < 0.5) & np.isfinite(gate), gate, p)


def run():
    x, y, g, ids, base = cv.at.inputs()
    n = len(y)
    data = ns.inputs(x, g)
    i = np.flatnonzero(data[3][:n])
    plans = layout(data, i)
    observed, mean, groups = allocation(x, data)
    z = aggregate(np.stack([observed, mean, observed - mean]), plans, len(i))
    np.testing.assert_allclose(z[0], ns.design(data)[:, :, i], rtol=0, atol=1e-10)
    spec, eta, gate, prior = training(x, y, g, ids, base, i)
    values, best = estimate(z, spec)
    old, expected, delta = values
    split = expected + delta
    variations = np.stack([split, expected, delta, (old + split) / 2])
    adjusted = apply(eta, gate, variations - old)
    parts = list(zip(prior, adjusted.transpose(1, 0, 2), strict=True))
    score = cv.up.sleep_propensity.assess
    earlier, ok = score(y[i], g[i], parts[:-1], ARMS)
    last, _ = score(y[i], g[i], parts[-1:], ARMS)
    compare = [(v[1], v[:1]) for _, v in parts]
    relative, _ = score(y[i], g[i], compare[:-1], ["vs_expected"])
    target = y[i]
    reference = adjusted[1, :-1]

    def stats(p):
        hits = ((p >= 0.5) == target).astype(int) - ((reference >= 0.5) == target)
        gain = np.log(np.where(target, p / reference, (1 - p) / (1 - reference)))
        return np.column_stack([hits.sum((1, 2)), gain.sum((1, 2))])

    real = stats(adjusted[:1, :-1])[0]
    rng = np.random.default_rng(SEED)
    permuted = []
    size = 20
    for start in range(0, 999, size):
        b = min(size, 999 - start)
        draws = np.zeros((b, *mean.shape))
        for ids_group, states in groups:
            index = rng.integers(states.shape[-1], size=(b, len(ids_group)))
            sample = states[:, np.arange(len(ids_group)), index].transpose(1, 0, 2)
            draws[:, :, ids_group] = sample - mean[:, ids_group]
        extra = estimate(aggregate(draws, plans, len(i)), spec)[0]
        permuted.append(stats(apply(eta, gate, expected - old + extra)[:, :-1]))
    null = np.vstack(permuted)
    assert null.shape == (999, 2)
    tail = (1 + np.sum(null >= real - 1e-9, axis=0)) / 1000
    advance = ok and (tail <= 0.05).all() and all(last["split"][m][0] > 0 for m in ("net", "log_gain"))
    report = dict(
        protocol="96fe86c5",
        affected_train=len(i),
        affected_test=int(data[3][n:].sum()),
        shuffled_donors=sum(len(rows) for rows, _ in groups),
        indicators=ns.FEATURES,
        median_radii=(np.median(best, axis=2) + 1).tolist(),
        radius_methods=["original", "expected", "excess"],
        primary_methods=ARMS,
        order=["mean", "lower", "upper"],
        previous=earlier,
        sixfold=last,
        previous_increment=relative["vs_expected"],
        permutation=dict(
            seed=SEED,
            repeats=len(null),
            metrics=["net", "log_gain"],
            original=(real / 6).round(5).tolist(),
            quantiles=[0.025, 0.5, 0.975],
            interval=np.quantile(null / 6, [0.025, 0.5, 0.975], axis=0).round(5).tolist(),
            upper=tail.tolist(),
        ),
        common_wrong=[int(((z >= 0.5) != target).all(0).sum()) for z in (prior, adjusted[0])],
        advance=bool(advance),
        limits="The control varies service labels on known Earth bills only when used as neighbor attributes. It conditions on previous model selection and the original base predictions. Panels reuse development labels.",
    )
    print(report["permutation"], report["common_wrong"], advance, flush=True)
    (cv.REPORT / "neighbor_allocation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
