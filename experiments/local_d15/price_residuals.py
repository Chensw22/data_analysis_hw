"""Link training residuals through the posterior distribution over reference charges."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import deck_regional as dr
from experiments.local_d15 import conditional_fares as cf
from experiments.local_d15.full_roster import cv, sc, rn

NAMES = ("different", "pooled", "same", "reverse", "displaced")


def geometry():
    x, g, ids = cf.jf.roster()
    assert dr.sha256(dr.PATH) == json.loads((dr.REPORT / "deck_regional.json").read_text())["sha256"]
    with np.load(dr.PATH) as data:
        cv.equal(data["ids"], ids)
        post = data["columns"][:, 1] ** 2
    tariffs = cf.pt.port_lattice.counts()
    banks = []
    diag = {}
    for h, i, L, w, a, r, _ in cf.ap.inputs(x, g):
        level = cf.ap.AGE[h, a] + cf.ap.ROUTE[h, r]
        code = np.unique(level, return_inverse=True)[1]
        z = L - cf.ap.AGE[h, a] - cf.ap.ROUTE[h, r]
        centers, base = cf.pt.catalog(h, tariffs, "paired")
        K = cf.pt.densities(z, np.hypot(w, 0.15), cf.ap.PEAK[h], centers, base)
        theta, rate = cf.pt.fit(K, base, np.arange(len(i)))
        lo, hi = [m @ theta for m in K]
        p = np.where(np.isfinite(post[i]), post[i], rate * hi / ((1 - rate) * lo + rate * hi))
        assert np.all((0 <= p) & (p <= 1)) and np.all(np.diff(centers) > 0)
        weights = K[0].multiply(theta).multiply(((1 - p) / lo)[:, None]) + K[1].multiply(theta).multiply(
            (p / hi)[:, None]
        )
        np.testing.assert_allclose(np.asarray(weights.sum(1)).ravel(), 1, rtol=0, atol=1e-10)
        weights = weights.tocsr()[:, :-1]
        name = cf.ap.HOME[h]
        banks.append((i, code, weights))
        top = weights.max(axis=1).toarray().ravel()
        diag[name] = dict(
            rows=len(i),
            prices=len(centers),
            strong=int((top >= 0.8).sum()),
            mass=round(float(weights.sum()), 6),
        )
    cv.equal([d["strong"] for d in diag.values()], [1427, 816, 200])
    return banks, ids, g, diag


def fit(banks, t, q, labels, p):
    target = np.zeros((len(NAMES), len(q)))
    for rows, code, Z in banks:
        u, train, ti = np.intersect1d(rows, t, return_indices=True)
        v, ask, qi = np.intersect1d(rows, q, return_indices=True)
        cv.equal(u, t[ti])
        cv.equal(v, q[qi])
        d = labels[ti] - p[ti]
        w = p[ti] * (1 - p[ti])

        def totals(j):
            A = Z[train[j]]
            return A.T @ d[j], A.power(2).T @ w[j]

        grad, hess = totals(slice(None))
        for k in np.unique(code[ask]):
            j = code[ask] == k
            idx = qi[j]
            mat = Z[ask[j]]
            a, b = totals(code[train] == k)
            beta = (grad - a) / (16 + hess - b)
            target[:, idx] = np.stack(
                [
                    mat @ beta,
                    mat @ (grad / (16 + hess)),
                    mat @ (a / (16 + b)),
                    mat @ (-beta),
                    mat @ np.roll(beta, 1),
                ]
            )
    return target


def run():
    banks, roster, orders, diag = geometry()
    x, y, g, ids = cv.b.load_manifest()
    cv.equal(ids, roster)
    cv.equal(orders, g)
    fold, final, _, hashes = sc.inputs(y, g, ids)
    splits = []
    for count, p in zip((6, 12), final[1:], strict=True):
        f = fold % count
        shift = np.full((len(NAMES), len(y)), np.nan)
        for k, (t, q, teacher) in enumerate(rn.signed_tariff.teachers("new", x, y, g, ids, f)):
            cv.equal(t, np.flatnonzero(f != k))
            cv.equal(q, np.flatnonzero(f == k))
            assert not np.intersect1d(g[t], g[q]).size
            shift[:, q] = fit(banks, t, q, y[t], teacher)
        assert np.isfinite(shift).all()
        cv.equal(shift[0], -shift[3])
        adjusted = np.where(shift == 0, p, expit(logit(p) + shift))
        splits.append((p, adjusted))
        print(count, ((adjusted >= 0.5) == y).sum(1), flush=True)
    stats, ok = cv.up.sleep_propensity.assess(y, g, splits, NAMES)
    wrong = ~((final[1:] >= 0.5) == y).any(0)
    for j, name in enumerate(NAMES):
        p = np.stack([values[j] for _, values in splits])
        ref = final[1:]
        good = (p >= 0.5) == y
        gain = good.astype(int) - ((ref >= 0.5) == y)
        log = np.log(np.where(y, p / ref, (1 - p) / (1 - ref)))
        by_planet = {}
        for key, (i, _, _) in zip(diag, banks, strict=True):
            ix = i[i < len(y)]
            by_planet[key] = dict(
                held=len(ix), net=gain[:, ix].sum(1).tolist(), log=log[:, ix].sum(1).round(6).tolist()
            )
        net = gain.sum(1)
        cv.equal(net, np.sum([v["net"] for v in by_planet.values()], axis=0))
        cv.equal(net, np.subtract(stats[name]["fixed"], stats[name]["harmed"]))
        stats[name].update(
            net_by_split=net.tolist(), common_fixed=int((wrong & good.all(0)).sum()), by_planet=by_planet
        )
    primary = stats[NAMES[0]]
    keep = (
        ok
        and min(primary["net_by_split"]) > 0
        and min(primary["by_split_log_gain"]) > 0
        and primary["log_gain"][0] > stats["displaced"]["log_gain"][0]
    )
    result = dict(
        protocol="4b06c61f",
        sources=hashes,
        weights=diag,
        results=stats,
        advance=bool(keep),
        limits="Reference weights use visible registration, spending and deck only. Each outer fold uses training outcomes only. Both holdouts reuse development data.",
    )
    (cv.REPORT / "price_residuals.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
