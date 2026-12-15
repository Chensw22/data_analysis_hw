"""Integrate a common uniform fare rank for local cohorts of same-deck orders."""

import json
import numpy as np
from scipy.special import expit, log_expit, log_ndtr, ndtr
from threadpoolctl import threadpool_limits
from experiments.local_d15 import fare_pairs as fp
from experiments.local_d15.fare_pairs import tp, cv, ct, sc, lin

PROTOCOL = "1fd69d1e"
NAMES = ("mixture", "shared", "half", "fixed", "pairs", "nearest")


def edges(x, g, i):
    planet = x.HomePlanet.iloc[i].map({"Earth": 0, "Mars": 1}).to_numpy(int)
    banks = fp.neighbors(x, g, i, planet)
    src, dst, w, same = (np.concatenate(col) for col in zip(*(a[0] for a in banks), strict=True))
    src, dst, k = src[same], dst[same], w[same]
    order = np.lexsort((dst, -k, g[i[dst]], src))
    a, b, k = src[order], dst[order], k[order]
    first = np.r_[True, (a[1:] != a[:-1]) | (g[i[b[1:]]] != g[i[b[:-1]]])]
    steps = np.searchsorted(a, np.arange(len(i) + 1))
    return b, k, first, steps


def integrate(p, r, x, y):
    # Each reference has one likelihood discontinuity. Insert the query
    # breakpoint with zero change to integrate the two regions separately.
    cuts = np.r_[p, r]
    order = np.argsort(cuts)
    widths = np.diff(np.r_[0.0, cuts[order], 1.0])
    stop = int(np.argmin(order)) + 1
    logweight = x.sum() + np.r_[0.0, np.cumsum(np.r_[0.0, y - x][order])]
    level = logweight.max()
    v = widths * np.exp(logweight - level)
    shared = v[:stop].sum() / v.sum()
    log_ratio = level + np.log(v.sum())
    mix = p + expit(log_ratio) * (shared - p)
    half = widths * np.exp(0.5 * (logweight - level))
    return mix, shared, half[:stop].sum() / half.sum(), (shared + p) / 2


def infer(u, lo, hi, table, t, labels, q):
    peers, k, first, steps = table
    allowed = np.zeros(len(u), bool)
    allowed[t] = True
    w = expit(u)
    sign = 2.0 * labels - 1
    a = log_ndtr(sign * lo[t])
    b = log_ndtr(sign * hi[t])
    marginal = np.logaddexp(a + log_expit(-u[t]), b + log_expit(u[t]))
    gain = np.full((3, len(u)), np.nan)
    gain[:, t] = b - marginal, a - marginal, expit(u[t] + b - a) - w[t]
    pred = np.tile(w[q], (len(NAMES), 1))
    size = []
    for col, i in enumerate(q):
        loc = np.arange(steps[i], steps[i + 1])
        loc = loc[allowed[peers[loc]]]
        if not len(loc):
            continue
        j = peers[loc]
        coef = np.minimum(w[i] / w[j], expit(-u[i]) / expit(-u[j]))
        pred[4, col] += np.dot(coef * gain[2, j], k[loc]) / (1 + k[loc].sum())
        use = loc[first[loc]]
        assert len(use) > 0 and (k[use] <= 1).all()
        j = peers[use]
        size.append(len(use))
        lk = np.log(k[use])
        rest = np.full(len(use), -np.inf)
        np.log(1 - k[use], out=rest, where=k[use] < 1)
        x, y = np.logaddexp(rest, lk + gain[:2, j])
        pred[:4, col] = integrate(w[i], w[j], x, y)
        pick = np.argmax(k[use])
        m = j[pick]
        slope = min(w[i] / w[m], expit(-u[i]) / expit(-u[m]))
        pred[-1, col] += k[use[pick]] * slope * gain[2, m]
        if len(j) == 1:
            np.testing.assert_allclose(pred[1, col], pred[-1, col], atol=1e-11, rtol=0)
    prob = ndtr(lo[q]) + np.vstack([w[q], pred]) * (ndtr(hi[q]) - ndtr(lo[q]))
    return prob, dict(with_ref=len(size), multiple=int(np.sum(np.array(size) > 1)), max_refs=max(size))


def compare(theta, material, t, labels, q):
    x, z, v, table = material
    lo = x @ theta[: x.shape[1]]
    hi = lo + 3 * theta[-1]
    u = v + z @ theta[x.shape[1] : -1]
    return infer(u, lo, hi, table, t, labels, q)


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    f, final, _, hashes = sc.inputs(y, g, ids)
    pay, _, arrays = lin.design(x, g, ids)
    i = pay[pay < len(y)]
    A, _, R, _, Z, V = arrays
    material = (np.c_[A, R], Z, V, edges(x, g, i))
    full, native, fits = [], [], {}
    for m, ref in zip((6, 12), final[1:], strict=True):
        a, b, fits[m] = tp.panel(args, pay, arrays, material, f % m, ref, compare, NAMES)
        full.append(a)
        native.append(b)
    stats, ok = ct.summarize(y, g, final, full, np.isin(np.arange(len(y)), i), NAMES)

    def diff(pairs, names):
        r, _ = cv.up.sleep_propensity.assess(y[i], g[i], pairs, names)
        for v in r.values():
            v["net_by_split"] = np.subtract(v["fixed"], v["harmed"]).tolist()
        return r

    direct = diff(native, NAMES)
    vs_pairs = diff([(v[4], v[:4]) for _, v in native], NAMES[:4])
    passed = ok and all(
        min(r["mixture"][k]) > 0 for r in (direct, vs_pairs) for k in ("net_by_split", "by_split_log_gain")
    )
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        stats=stats,
        native=direct,
        vs_pairs=vs_pairs,
        coverage=fits,
        advance=bool(passed),
        limits="One local reference set per query. The same-deck pair control was chosen after examining the three-planet development results.",
    )
    (cv.REPORT / "shared_rank.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
