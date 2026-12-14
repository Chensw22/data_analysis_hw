"""Test whether the age adjustment on a bill always follows the recorded age."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import joint_fares as jf
from experiments.local_d14.roster_contrasts import sha256

ap, pt, pp = jf.ap, jf.pt, jf.pp
PROTOCOL = "925d9763"
METHODS = ("reference", "estimated", "fixed", "reflected")
CACHED = jf.ROOT / "artifacts/local_d15" / PROTOCOL / "ratio.npz"


def fit(pair, prior, age, assignment, train, fixed):
    n = len(age)
    size = int(train.sum())
    pseudo = 1 + 30 * assignment
    init = pseudo / pseudo.sum(axis=1, keepdims=True)
    prob = 0.9 * assignment + 0.1 / assignment.shape[1] if fixed else init
    theta, rate = prior.copy(), 0.2
    base, up = pair
    for _ in range(80):
        w = prob[age].T
        low, high = [(m @ theta).reshape(-1, n) for m in pair]
        p = (1 - rate) * low + rate * high
        # The same passenger has one normalizer across all ages and both prices.
        adj = w * (train / (p * w).sum(axis=0))
        grad = (1 - rate) * (base.T @ adj.ravel()) + rate * (up.T @ adj.ravel())
        theta = (theta * grad + 100 * prior) / (100 + size)
        rate = (2 + rate * (adj * high).sum()) / (10 + size)
        if not fixed:
            count = pseudo + np.eye(3)[age].T @ (adj * p).T
            prob = count / count.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(theta.sum(), 1, atol=1e-11, rtol=0)
    np.testing.assert_allclose(prob.sum(axis=1), 1, atol=1e-11, rtol=0)
    joint = np.stack([(m @ theta).reshape(-1, n) * prob[age].T for m in pair])
    weighted = (1 - rate) * joint[0] + rate * joint[1]
    posterior = weighted / weighted.sum(axis=0)
    match = assignment[age].T
    # Change in the probability that a different offset explains this bill.
    evidence = ((prob[age].T - posterior) * match).sum(axis=0)
    return joint.sum(axis=1), rate, prob, evidence


def planet(h, group, z, sd, age, f, table):
    support, prior = pt.catalog(h, table, "paired")
    peak = ap.PEAK[h]
    offsets, idx = np.unique(ap.AGE[h], return_inverse=True)
    assignment = np.eye(len(offsets))[idx]
    delta = ap.AGE[h, age] - offsets[:, None]

    def kernel(x):
        return pt.densities(
            x.ravel(), np.broadcast_to(np.hypot(sd, 0.15), x.shape).ravel(), peak, support, prior
        )

    old, new, reflected = [kernel(a) for a in (z, z + delta, z - delta)]
    bank = pp.kernels(group, z, sd, peak)
    ratios = np.full((2, len(z)), np.nan)
    ll = np.zeros((len(METHODS), 4))
    params = []
    evidence = np.full_like(ratios, np.nan)
    for k in range(4):
        q = f == k
        assert not np.intersect1d(group[q], group[~q]).size
        theta, ref_rate = pt.fit(old, prior, np.flatnonzero(~q))
        ref = np.stack([m @ theta for m in old])
        for j, method in enumerate(METHODS):
            if j == 0:
                cat, rate = ref, ref_rate
            else:
                pair = reflected if method == "reflected" else new
                cat, rate, prob, change = fit(pair, prior, age, assignment, ~q, method == "fixed")
                if method in ("estimated", "reflected"):
                    evidence[int(method == "reflected"), q] = change[q]
                if method == "estimated":
                    params.append(dict(rate=float(rate), probabilities=prob.round(10).tolist()))
            m = pp.densities(group, z, peak, bank, cat, rate, ~q, 0.5)[:, q]
            ll[j, k] = np.log((1 - rate) * m[0] + rate * m[1]).sum()
            if j < 2:
                ratios[j, q] = np.log(m[1] / m[0])
    return ratios, ll, dict(offsets=offsets.tolist(), fits=params), evidence


def study():
    x, g, ids = jf.roster()
    orders, inv = np.unique(g, return_inverse=True)
    fold = (np.random.default_rng(pt.SEED).permutation(len(orders)) % 4)[inv]
    table = pt.port_lattice.counts()
    previous = json.loads((pt.REPORT / "peer_prices.json").read_text())["by_fold_log_density"]
    total = np.zeros((len(METHODS), 4))
    details = {}
    ratios = np.full((2, len(g)), np.nan)
    for h, i, L, sd, a, r, _ in ap.inputs(x, g):
        z = L - ap.AGE[h, a] - ap.ROUTE[h, r]
        home = ap.HOME[h]
        ratios[:, i], ll, diag, _ = planet(h, g[i], z, sd, a, fold[i], table)
        np.testing.assert_allclose(ll[0], previous[home]["combined"], rtol=0, atol=0.000051)
        gain = ll - ll[0]
        total += gain
        details[home] = dict(**diag, log_density=ll.round(8).tolist(), delta=gain.sum(1).round(5).tolist())
        print(home, gain.sum(1).round(3), flush=True)
        if h == 1:
            print(ll[1, 0], diag["fits"][0], flush=True)
    assert (np.isfinite(ratios).sum(1) == 6456).all()
    values = total.sum(1)
    passed = bool(values[1] > max(values[0], values[2], values[3]) and (total[1] > 0).sum() >= 3)
    result = dict(
        protocol=PROTOCOL,
        methods=METHODS,
        details=details,
        by_fold=total.round(6).tolist(),
        totals=values.round(6).tolist(),
        pass_density=passed,
        limits="Only competition-visible covariates and the aggregate fare prior enter the density check. The variation of bill offsets with age was explored in advance.",
    )
    if passed:
        CACHED.parent.mkdir(exist_ok=True)
        np.savez_compressed(CACHED, ids=ids, groups=g, fold=fold, ratios=ratios)
        result["sha256"] = sha256(CACHED)
    print(total.round(3), values.round(3), passed, flush=True)
    (jf.REPORT / "age_offsets.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        study()
