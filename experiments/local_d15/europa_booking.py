"""Select a single latent payer per booking for deck likelihoods and update tariff odds."""

import json
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from experiments.local_d15 import europa_bands as eb

PROTOCOL = "eb719bd3"
DECKS = ("uniform", "individual", "first", "largest", "geometric", "same_uniform")
MODES = ("uniform", "plain", "individual", "parties_only")
equal = np.testing.assert_array_equal


def booked(g, fold, arrays):
    X, L, z, sd, w, Y = arrays
    low, high = np.empty_like(Y), np.empty_like(Y)
    idx, p = eb.panel(g, fold, arrays)
    equal(idx, np.arange(len(g)))
    for k in np.unique(fold):
        t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        assert not np.intersect1d(g[t], g[q]).size
        labels = Y.copy()
        labels[q] = np.nan
        low[q], high[q] = eb.predict(t, q, X, L, z, sd, w, labels, components=True)
    M = (1 - w[:, None]) * low + w[:, None] * high
    np.testing.assert_allclose(M, p[-1], rtol=0, atol=1e-12)
    group, first, inv, size = np.unique(g, return_index=True, return_inverse=True, return_counts=True)
    leader = np.lexsort((np.arange(len(g)), -L, g))[np.r_[0, np.cumsum(size[:-1])]]
    equal(g[leader], group)

    def mean(values):
        out = np.zeros((len(group), values.shape[1]))
        np.add.at(out, inv, values)
        return (out / size[:, None])[inv]

    avg = mean(M)
    choices = np.stack([avg, M, M[first[inv]], M[leader[inv]], softmax(mean(np.log(M)), axis=1), mean(p[1])])
    np.testing.assert_allclose(choices.sum(2), 1, atol=1e-12, rtol=0)
    # A person's observed deck is used only after their whole order is removed from the source.
    other = avg * size[inv, None] - M
    s0 = ((other + low) * Y).sum(1)
    s1 = ((other + high) * Y).sum(1)
    log_ratio = np.log(s1 / s0)
    direct = np.log((high * Y).sum(1) / (low * Y).sum(1))
    equal(log_ratio[size[inv] == 1], direct[size[inv] == 1])
    # Sum over every possible deciding passenger, including cases with mixed decks.
    for j in np.flatnonzero(size > 1):
        q = np.flatnonzero(inv == j)
        for i in q:
            d = Y[i].argmax()
            marginal = [sum((mode[a, d] if a == i else M[a, d]) for a in q) for mode in (low, high)]
            np.testing.assert_allclose(marginal, [s0[i], s1[i]], rtol=0, atol=1e-13)
            np.testing.assert_allclose(
                np.dot([1 - w[i], w[i]], marginal) / len(q), avg[i, d], atol=1e-13, rtol=0
            )
    return choices, np.stack([log_ratio, np.zeros_like(log_ratio), direct, log_ratio * (size[inv] > 1)])


def summarize(g, Y, choices):
    group, inv, size = np.unique(g, return_inverse=True, return_counts=True)
    multi = size > 1
    equal([multi.sum(), size[multi].sum()], [251, 561])

    def average(v):
        data = np.zeros((len(group), len(DECKS)))
        np.add.at(data, inv, v.T)
        return data / size[:, None]

    ll = average(np.log((choices * Y).sum(-1)))
    acc = average(choices.argmax(2) == Y.argmax(1))
    rng = np.random.default_rng(20270310)
    count = rng.multinomial(multi.sum(), np.ones(multi.sum()) / multi.sum(), 7500)

    def score(a):
        z = a[multi] - a[multi, 1, None]
        lo, hi = np.quantile(count @ z, [0.025, 0.975], axis=0)
        return np.c_[z.sum(0), lo, hi].round(5)

    delta = score(ll)
    net = score(acc)
    return {
        name: dict(
            log_gain=delta[j].tolist(),
            net=net[j].tolist(),
            mean_correct=round(float(acc[multi, j].mean()), 5),
        )
        for j, name in enumerate(DECKS)
    }


def decks():
    i, g, folds, arrays = eb.data()
    w, Y = arrays[-2:]
    old = json.loads((eb.REPORT / "europa_bands.json").read_text())
    assert old["protocol"] == eb.PROTOCOL
    by_split = {}
    signals = []
    for key in ("blocks", "random"):
        choices, vals = booked(g, folds[key], arrays)
        prev = old["stats"][key]["joined"]
        equal((choices[1].argmax(1) == Y.argmax(1)).sum(), prev["correct"])
        np.testing.assert_allclose(np.log((choices[1] * Y).sum(1)).sum(), prev["ll"], atol=5.1e-6, rtol=0)
        by_split[key] = summarize(g, Y, choices)
        signals.append(vals)
        print(key, by_split[key], flush=True)
    passed = all(d["uniform"]["log_gain"][0] > 0 and d["uniform"]["net"][0] >= 0 for d in by_split.values())
    return by_split, passed, (i, g, w, np.mean(signals, axis=0))


def run():
    stats, ok, features = decks()
    result = dict(
        protocol=PROTOCOL,
        source=eb.PROTOCOL,
        deck=stats,
        deck_pass=ok,
        transport=None,
        advance=False,
        limits="An order may occupy multiple decks. No transport labels enter the masked booking model. Repeated validation uses the same passengers.",
    )
    if ok:
        result["transport"] = transport(*features)
        result["advance"] = result["transport"]["passed"]
    (eb.REPORT / "europa_booking.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def transport(index, orders, w, signals):
    from experiments.local_d15 import europa_transfer as et, adjacent_covariance as ac
    from scipy.special import expit

    x, y, g, ids = et.cv.b.load_manifest()
    f, final, _, hashes = et.sc.inputs(y, g, ids)
    i, h, arrays = et.sp.design(x, g, ids)
    equal(i[h == 2], index)
    equal(g[index], orders)
    np.testing.assert_allclose(expit(arrays[-1][h == 2]), w, rtol=0, atol=1e-12)
    inside = np.flatnonzero(i < len(y))
    keep = inside[h[inside] == 2]
    target = i[keep]
    equal(len(target), 944)
    designs = []
    for signal in signals:
        V = arrays[-1].copy()
        V[h == 2] += signal
        designs.append((*arrays[:-1], V))
    parts = []
    native = []
    additions = []
    for m, ref in zip((6, 12), final[1:], strict=True):
        fold = f % m
        pred = np.full((len(MODES), len(keep)), np.nan)
        for k in range(m):
            t = inside[fold[i[inside]] != k]
            q = np.flatnonzero(fold[target] == k)
            assert not np.intersect1d(g[i[t]], g[target[q]]).size
            for j, design in enumerate(designs):
                _, b = et.sp.fit([a[t] for a in design], y[i[t]])
                pred[j, q] = et.prob(b, [a[keep[q]] for a in design])
        assert np.isfinite(pred).all()
        out = np.tile(ref, (len(MODES), 1))
        out[:, target] = 0.75 * ref[target] + 0.25 * pred
        parts.append((ref, out))
        native.append((pred[1], pred[[0, 2, 3]]))
        additions.append((out[1, target], out[[0, 2, 3]][:, target]))
    stats, ok = et.ct.summarize(y, g, final, parts, np.isin(np.arange(len(y)), target), MODES)
    old = json.loads((eb.REPORT / "europa_transfer.json").read_text())["stats"]["plain"]
    for name in ("fixed", "harmed", "by_split_log_gain"):
        equal(stats["plain"][name], old[name])

    def assess(pairs):
        return et.cv.up.sleep_propensity.assess(y[target], g[target], pairs, (MODES[0], *MODES[2:]))[0]

    delta = assess(additions)
    d = delta["uniform"]
    same = ac.unanimous(y, g, ids, f, parts, MODES)
    passed = ok and min(np.subtract(d["fixed"], d["harmed"])) > 0 and min(d["by_split_log_gain"]) > 0
    return dict(
        sources=hashes,
        stats=stats,
        native=assess(native),
        vs_plain=delta,
        consensus=same,
        passed=bool(passed),
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
