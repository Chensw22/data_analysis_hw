"""Estimate price-model shares inside each held booking partition using only visible bills."""

import json
import numpy as np
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits
from experiments.local_d15 import joint_fares as jf

pp, pt, ap = jf.pp, jf.pt, jf.ap
PROTOCOL = "af2d8e69"
NAMES = ("reference", "origin", "pooled", "half")
CACHED = jf.ROOT / "artifacts/local_d15" / PROTOCOL / "ratio.npz"


def estimate_share(scores):
    base, alt = scores
    delta = alt - base

    def grad(w):
        return (delta / (base + w * delta)).sum() + 1 / w - 1 / (1 - w)

    w = brentq(grad, 1e-10, 1 - 1e-10, xtol=1e-14)
    assert abs(grad(w)) < 1e-6 and 0 < w < 1
    return w


def forecast(h, g, z, sd, fold, table):
    peak = ap.PEAK[h]
    support, prior = pt.catalog(h, table, "paired")
    K = pt.densities(z, np.hypot(sd, 0.15), peak, support, prior)
    bank = pp.kernels(g, z, sd, peak)

    def pair(mask):
        t = np.flatnonzero(mask)
        assert not np.intersect1d(g[t], g[~mask]).size
        theta, mix = pt.fit(K, prior, t)
        cat = np.stack([m @ theta for m in K])
        ref = pp.densities(g, z, peak, bank, cat, mix, mask, 0.5)[:, ~mask]
        mats, weight = jf.design(t, K, bank, prior, (0.10, 0.05, 0.20)[h])
        theta, rate = jf.fit(mats, weight, t, g, "joint")
        both = np.stack([m[~mask] @ theta for m in mats])
        density = np.stack([ref, both])
        totals = np.stack([(1 - mix) * ref[0] + mix * ref[1], (1 - rate) * both[0] + rate * both[1]])
        assert (totals > 0).all()
        return density, totals

    inner = np.full((4, 2, len(g)), np.nan)
    outer = np.full((2, 2, len(g)), np.nan)
    summed = np.full((2, len(g)), np.nan)
    for k in range(4):
        q = fold == k
        outer[:, :, q], summed[:, q] = pair(~q)
        for j in range(k):
            p = fold == j
            # Both fits share the same training orders when the two held folds change roles.
            dropped = q | p
            _, scores = pair(~dropped)
            inner[k][:, p] = scores[:, p[dropped]]
            inner[j][:, q] = scores[:, q[dropped]]
    assert np.isfinite(outer).all() and np.isfinite(summed).all()
    for k in range(4):
        np.testing.assert_array_equal(np.isfinite(inner[k, 0]), fold != k)
    return [inner[k][:, fold != k] for k in range(4)], outer, summed


def study():
    x, g, ids = jf.roster()
    orders, inv = np.unique(g, return_inverse=True)
    f = (np.random.default_rng(pt.SEED).permutation(len(orders)) % 4)[inv]
    table = pt.port_lattice.counts()
    panels = []
    for h, i, L, sd, age, route, _ in ap.inputs(x, g):
        z = L - ap.AGE[h, age] - ap.ROUTE[h, route]
        panels.append((ap.HOME[h], i, *forecast(h, g[i], z, sd, f[i], table)))
    joint = np.array([estimate_share(np.hstack([row[2][k] for row in panels])) for k in range(4)])
    ratio = np.full((2, len(g)), np.nan)
    details = {}
    last = json.loads((jf.REPORT / "joint_fares.json").read_text())
    total = np.zeros((len(NAMES), 4))
    for home, i, inner, outer, summed in panels:
        w = np.array([estimate_share(pair) for pair in inner])
        mix = np.array([np.zeros(4), w, joint, np.full(4, 0.5)])[:, f[i]]
        m = summed[0] + mix * (summed[1] - summed[0])
        calc = np.array([np.log(summed[:, f[i] == k]).sum(1) for k in range(4)]).T
        np.testing.assert_allclose(calc, last["details"][home]["log_density"][:2], atol=0.0000051, rtol=0)
        gains = np.array([np.log(m[:, f[i] == k] / summed[0, f[i] == k]).sum(1) for k in range(4)]).T
        total += gains
        densities = (1 - mix[:2, None]) * outer[0] + mix[:2, None] * outer[1]
        ratio[:, i] = np.log(densities[:, 1] / densities[:, 0])
        details[home] = dict(
            weights=w.round(6).tolist(), gains=gains.round(5).tolist(), net=gains.sum(1).round(5).tolist()
        )
        print(home, w.round(3), gains.sum(1).round(4), flush=True)
    values = total.sum(1)
    passed = bool(values[1] > max(values[0], values[2], values[3]))
    assert ((np.isfinite(ratio)).sum(1) == 6456).all()
    report = dict(
        protocol=PROTOCOL,
        methods=NAMES,
        pooled=joint.round(6).tolist(),
        details=details,
        totals=values.round(6).tolist(),
        by_fold=total.round(6).tolist(),
        pass_density=passed,
        limits="Mixture estimation uses only visible bills of the outer training orders. Origin differences were known in advance from development checks.",
    )
    if passed:
        CACHED.parent.mkdir(exist_ok=True)
        np.savez_compressed(CACHED, ids=ids, groups=g, fold=f, ratios=ratio)
        from experiments.local_d14.roster_contrasts import sha256

        report["sha256"] = sha256(CACHED)
    print(values.round(4), passed, flush=True)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        result = study()
        (jf.REPORT / "fare_shares.json").write_text(json.dumps(result, indent=2) + "\n")
