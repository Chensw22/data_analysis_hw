"""Learn a low-amount offset from visible decks, then test its value for transport predictions."""

import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import integrated_deck as ind, rounded_rank as rr
from experiments.local_d15.linear_location import cv

NAMES = ("visible", "reverse", "supervised")


def hinge(L):
    small = np.maximum(0, (L.mean() - L) / L.std())
    return 0.6 * (small - small.mean()) / max(0.1, small.std())


def estimate(t, L, deck, u, r, z):
    prior, cfg, w, obs = rr.fit(t, L, deck, u, r)
    order = np.argsort(L[t], kind="stable")
    j = t[order]
    keep = np.r_[0.0, np.exp(-np.diff(L[j]) / cfg["width"])]
    offset = u + cfg["bias"] + cfg["scale"] * r

    def evaluate(beta):
        a = expit(offset + z * beta)
        ll, p = rr.dp.track(prior, obs[order], keep, 1 - a[j], a[j])
        return ll, a, p

    def loss(beta):
        ll, a, p = evaluate(beta[0])
        return 0.5 * beta[0] ** 2 - ll, beta + z[j] @ (a[j] - p)

    res = minimize(loss, [0.0], method="L-BFGS-B", jac=True, options=dict(maxiter=100, ftol=1e-10))
    assert res.success
    b = res.x[0]
    assert cfg["scale"] > 0
    return b, evaluate, prior, cfg, obs, j


def masked(g, f, L, y, u, r, z):
    p = np.full((4, len(g), 3), np.nan)
    slopes = []
    for k in range(5):
        t, q = np.flatnonzero(f != k), np.flatnonzero(f == k)
        assert not np.intersect1d(g[t], g[q]).size
        b, estimate_at, prior, cfg, obs, _ = estimate(t, L, y[t], u, r, z)
        slopes.append(round(float(b), 5))
        a, v = [estimate_at(h)[1] for h in (0, b)]
        for i, (donor, query) in enumerate(((a, a), (v, v), (v, a), (a, v))):
            p[i, q] = rr.predict(L[t], L[q], np.r_[donor[t], query[q]], obs, prior, cfg)
    np.testing.assert_allclose(p.sum(2), 1.0, rtol=0, atol=1e-11)
    ll = np.log(p[:, np.arange(len(y)), y]).sum(1)
    brier = ((p - np.eye(3)[y]) ** 2).sum((1, 2))
    hit = (p.argmax(2) == y).sum(1)
    return dict(
        beta=slopes,
        log_gain=(ll - ll[0]).round(6).tolist(),
        brier_reduction=(brier[0] - brier).round(6).tolist(),
        correct=hit.tolist(),
    )


def designs(pay, arrays, g):
    A, B, R, S, Z, V = arrays
    extra = np.zeros((len(pay), 2))
    plain, post = np.full((2, 3, len(pay)), np.nan)
    details = {}
    for h, idx, groups, fold, L, _, u, r, y in rr.visible():
        j = np.searchsorted(pay, idx)
        cv.equal(pay[j], idx)
        cv.equal(groups, g[idx])
        z = hinge(L)
        extra[j, h] = z
        random = masked(groups, fold, L, y, u, r, z)
        block = masked(groups, (groups // 128) % 5, L, y, u, r, z)
        b, estimate_at, _, _, _, order = estimate(np.arange(len(L)), L, y, u, r, z)
        for k, d in enumerate((0, b, -b)):
            _, a, p = estimate_at(d)
            plain[k, j] = logit(a.clip(1e-6, 1 - 1e-6))
            post[k, j[order]] = logit(p.clip(1e-6, 1 - 1e-6))
        shift = abs(expit(post[1, j]) - expit(post[0, j]))
        home = rr.dp.ps.ap.HOME[h]
        details[home] = dict(
            random=random, block=block, beta=round(float(b), 7), post_over_01=int((shift > 0.1).sum())
        )
        print(home, details[home], flush=True)
    np.testing.assert_allclose(expit(plain[0]), expit(Z[:, -2] / 0.3), rtol=0, atol=1e-10)
    np.testing.assert_allclose(expit(post[0]), expit(V), rtol=0, atol=1e-10)
    options = [arrays]
    for k in (1, 2):
        fields = np.c_[Z[:, :-2], 0.3 * plain[k], 0.3 * (post[k] - plain[k])]
        options.append((A, B, R, S, fields, post[k]))
    options.append((A, B, R, S, np.c_[Z, extra], V))
    return options, details


def predict(x, y, g, ids, base, options, pay):
    i, bills = ind.forecasts(x, y, g, ids, base, pay, options)
    parts, details = ind.rn.forecasts(x, y, g, ids, base)
    old = json.loads((cv.REPORT / "combined_neighbors.json").read_text())
    cv.equal(list(details["totals"]), old["panels"])
    out = []
    for (p, v), alt in zip(parts, bills, strict=True):
        joint = np.tile(v[0], (len(alt), 1))
        joint[:, i] = 0.75 * joint[:, i] + 0.25 * alt
        out.append(joint)
    result = np.stack(out, axis=1)
    cv.equal(((result[0] >= 0.5) == y).sum(1), old["correct"][-1])
    return result


def summary(pred, y, g, cell):
    score = cv.up.sleep_propensity.assess
    pairs = list(zip(pred[0], pred[1:].transpose(1, 0, 2), strict=True))
    earlier, ok = score(y, g, pairs[:-1], NAMES)
    last, _ = score(y, g, pairs[-1:], NAMES)
    hit = (pred >= 0.5) == y
    err = ~hit.any(1)
    passed = ok and all(last[NAMES[0]][m][0] > 0 for m in ("net", "log_gain")) and err[1].sum() < err[0].sum()
    counts = np.stack([np.bincount(cell[t], minlength=6) for t in err])
    return dict(
        previous=earlier,
        sixfold=last,
        correct=hit.sum(2).tolist(),
        common_by_group=counts.tolist(),
        common=err.sum(1).tolist(),
        common_recovered=(err[0] & ~err).sum(1).tolist(),
        common_added=(~err[0] & err).sum(1).tolist(),
        advance=bool(passed),
    )


def run():
    x, y, g, ids, base = cv.at.inputs()
    pay, _, arrays = ind.pc.lin.design(x, g, ids)
    options, aux = designs(pay, arrays, g)
    pred = predict(x, y, g, ids, base, options, pay)
    cell = cv.at.profiles(x, g)[0][: len(y)]
    main = summary(pred, y, g, cell)
    agreed = np.all((pred[0] >= 0.5) == (pred[0, 0] >= 0.5), axis=0)
    wrong = agreed & ((pred[0, 0] >= 0.5) != y)
    assert wrong.sum() == 895
    report = dict(
        protocol="deb3ac00",
        aux_methods=["base", "both", "training_only", "query_only"],
        decks=aux,
        methods=["base", *NAMES],
        order=["mean", "lower", "upper"],
        common_orders=len(np.unique(g[: len(y)][wrong])),
        disagreement=int((~agreed).sum()),
        **main,
        limits="Selected among exploratory deck contrasts. All transport fits keep the query booking out of training. Development labels are shared across panels.",
    )
    print(report["correct"], main["common"], main["advance"], flush=True)
    (cv.REPORT / "low_bill_prior.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
