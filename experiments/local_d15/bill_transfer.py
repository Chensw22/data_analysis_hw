"""Transfer a one-quarter paid-response mixture only if both starting predictions change."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import four_choice as choice, same_vote
from experiments.local_d15 import partial_charge as pc
from experiments.local_d15.linear_location import cv

NAMES = ("supported", "common", "historical_only")


def starts(eta, raw, stages, inner, pair, joint, pooled, cell, j):
    blend = (raw[0] + raw[1]) / 2
    paid = np.where(cell < 2, (blend + raw[2]) / 2, blend)
    historical = []
    for vote in (False, True):
        root = same_vote.reference(eta, vote)
        p = cv.up.extra.decisions(np.zeros(len(eta), int), stages, inner, root)[0]
        args = ((p[j], root[j]), raw[:, j], paid[j], stages[-1, j])
        _, trial = choice.b.variants(args, inner[:, -1, j], pair, joint, pooled)
        p = p.copy()
        p[j] = trial[choice.ARM]
        historical.append(p)
    price = np.full(len(eta), np.nan)
    price[j] = np.where(np.minimum(pair[0], pooled) >= 0.6, (pair[0] + pooled) / 2, np.nan)
    local = cv.upgrade(dict(ranked=paid, food_density=stages[-1]), raw, price)
    return local, np.stack(historical), paid


def calculate(t, q, local, historical, y, g, pay, arrays, rows, design):
    assert not np.intersect1d(g[t], g[q]).size and t.max() < len(y)
    held = np.flatnonzero(np.isin(pay, q))
    ask = np.isin(rows, q)
    i = np.r_[pay[held], rows[ask]]
    assert np.all(np.diff(q) > 0)
    pos = np.searchsorted(q, i)
    cv.equal(i, q[pos])
    p = local[pos]
    ref = historical[:, pos]
    blank = np.array([], int)

    def fit(train):
        tr = np.flatnonzero(np.isin(pay, train))
        params = pc.lin.coefficients(tr, blank, arrays, y[pay[tr]], blank, "separate")
        known, extra = pc.predict(params, arrays, held, design, ask, np.zeros(len(rows)))
        return np.r_[known.clip(1e-9, 1 - 1e-9), extra[0]]

    out = [fit(t)]
    for opt in (dict(seed=cv.SEED), dict(macro=True)):
        f = cv.b.partition(g[t], len(t), **opt)
        for k in range(3):
            assert not np.intersect1d(g[t[f != k]], g[t[f == k]]).size
            out.append(fit(t[f != k]))
    preds = np.stack(out)
    assert preds.shape == (7, len(i))
    a, b = p >= 0.5, ref >= 0.5
    change_local = (0.75 * p + 0.25 * preds >= 0.5) != a
    change_history = (0.75 * ref[:, None] + 0.25 * preds >= 0.5) != b[:, None]
    common = change_history & change_local & (a == b)[:, None, :]
    count = common[:, 1:].sum(1)
    flags = np.stack([common[:, 0] & (count >= 4), common[:, 0], change_history[:, 0]])
    return i, len(held), b, flags, change_local[0], count


def history(x, y, g, ids, context):
    predict, _, valid, _ = choice.m.u.setup(x, y, g, ids)
    pay, _, rows, _ = context
    cv.equal(pay, np.flatnonzero(valid))
    anchored, people, _ = choice.m.history_parts(x, y, g, ids, predict, valid, starts)
    data = []
    for k, ((p, ref, paid), subset) in enumerate(zip(anchored, people, strict=True)):
        t, q = same_vote.get_rows(f"fold{k}")
        with np.load(cv.up.CACHE / f"same_vote_fold{k}.npz") as z:
            np.testing.assert_allclose(paid, z["ranked"], atol=1e-10, rtol=0)
            missing = np.isin(q, rows)
            cv.equal(p[missing], z["stages"][-1, missing])
        i, n, b, flags, _, _ = calculate(t, q, p, ref, y, g, *context)
        cv.equal(subset, i[:n])
        good = b == y[i]
        net = np.where(good, -1, 1) * flags
        data.append((i, net, flags))
        print("historical", k, n, len(i) - n, flags[0].sum(1), flush=True)
    i = np.hstack([d[0] for d in data])
    net = np.concatenate([d[1] for d in data], axis=2)
    flags = np.concatenate([d[2] for d in data], axis=2)
    full = np.isin(i, pay)
    assert len(np.unique(i)) == len(i) == 3558 and full.sum() == 3191
    lower, upper = net.min(1), net.max(1)
    # A conservative gain of +1 must fix the passenger for both votes.
    # A conservative loss of -1 requires only one vote that makes it harmful.
    groups, ix = np.unique(g[i], return_inverse=True)
    weights = np.array([np.bincount(ix, weights=z) for z in lower]).T
    rng = np.random.default_rng(20270127)
    draws = []
    for _ in range(100):
        samples = rng.integers(0, len(groups), size=(100, len(groups)))
        draws.append(weights[samples].sum(1))
    bounds = np.quantile(np.vstack(draws), [0.025, 0.975], axis=0).T
    report = {}
    for j, name in enumerate(NAMES):

        def limits(indices):
            return [int(z[j, indices].sum()) for z in (lower, upper)]

        report[name] = dict(
            vote_changes=flags[j].sum(1).tolist(),
            vote_net=net[j].sum(1).tolist(),
            net_range=limits(slice(None)),
            complete=limits(full),
            partial=limits(~full),
            fixed_both=int((lower[j] > 0).sum()),
            harmed_either=int((lower[j] < 0).sum()),
            lower_interval=bounds[j].tolist(),
        )
    return report


def test(ids, y, g, context):
    n = len(y)
    with np.load(cv.up.CACHE / "upward_prices.npz") as z:
        cv.equal(z["ids"], ids)
        p = z["aligned"][n:]
    names, official = choice.scored()
    cv.equal(names, ids[n:])
    i, m, b, flags, a, count = calculate(
        np.arange(n), np.arange(n, len(g)), p, official[None], y, g, *context
    )
    assert m == 1598 and len(i) - m == 190
    old = p[i - n] >= 0.5

    def summarize(idx):
        final = flags[0, 0, idx]
        return dict(
            n=len(final),
            local=int(a[idx].sum()),
            already_best=int((a[idx] & (old[idx] != b[0, idx])).sum()),
            direct=int(flags[-1, 0, idx].sum()),
            common=int(flags[1, 0, idx].sum()),
            common_refits=count[0, idx][flags[1, 0, idx]].tolist(),
            supported=int(final.sum()),
            up=int((final & ~old[idx]).sum()),
            down=int((final & old[idx]).sum()),
        )

    complete = summarize(slice(None, m))
    assert complete["local"] == 35 and complete["already_best"] == 28
    return dict(complete=complete, partial=summarize(slice(m, None)))


def run():
    x, y, g, ids, _ = cv.at.inputs()
    data, pay, rows, service = pc.inputs(x, g)
    check, _, arrays = pc.lin.design(x, g, ids)
    cv.equal(pay, check)
    design = pc.partial_design(x, g, data, pay, rows, service)
    for _, _, w, _, _ in design[-1]:
        np.testing.assert_allclose(w[0].sum(1), 1)
    context = pay, arrays, rows, design
    hist = history(x, y, g, ids, context)
    actual = test(ids, y, g, context)
    print(hist, actual, flush=True)
    supported = hist["supported"]
    investigate = (
        supported["net_range"][0] > 0
        and supported["lower_interval"][0] > 0
        and any(a["supported"] for a in actual.values())
    )
    report = dict(
        protocol="ce56c736",
        historical_passengers=8532,
        eligible=dict(complete=3191, partial=367),
        vote_values=[False, True],
        required=4,
        refits=6,
        historical=hist,
        test=actual,
        investigate=investigate,
        limits="Intervals use order bootstrap of per-person lower gains. The unknown vote bounds hold conditional on the replayed continuous model. Subsequent parent changes and 161 unavailable passengers are not bounded. No test outcomes used.",
    )
    (cv.REPORT / "bill_transfer.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
