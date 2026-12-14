"""Compare two possible log prices with a bank of observations from other training bookings."""

import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from experiments.local_d14 import (
    aligned_prices as ap,
    bill_response as response,
    booking3,
    direct_density,
    late_transfer,
    sleep_propensity,
)
from experiments.local_d14.roster_contrasts import REPORT

ARMS = ("replace_half", "replace_all", "add_half", "negative_only", "unlabelled", "unaligned")
BANKS = ("anchors", "negative_only", "unlabelled", "unaligned")


def kernels(g, L, w, peak):
    result = []
    for d in (-peak, 0, peak):
        i, j, k = ap.neighbors(g, L, w, d)
        assert (g[i] != g[j]).all()
        result.append(csr_matrix((k, (i, j)), shape=(len(g), len(g))))
    return result


def inputs(x, g):
    groups, bank = response.design(x, g)
    for h, i, L, w, a, r, service in ap.inputs(x, g):
        home = ap.HOME[h]
        use = groups[home][i]
        rows = i[use]
        ok, base, basket, _ = bank[home]
        j = np.searchsorted(np.flatnonzero(ok), rows)
        np.testing.assert_array_equal(np.flatnonzero(ok)[j], rows)
        normalized = L - ap.AGE[h, a] - ap.ROUTE[h, r]
        aligned, raw = [kernels(g[rows], v[use], w[use], ap.PEAK[h]) for v in (normalized, L)]
        yield home, (rows, base[j], basket[j], service[use], aligned, raw)


def evidence(aligned, raw, t, labels, service):
    bank = np.zeros(len(service), bool)
    bank[t] = True
    assert len(t) == len(labels) == bank.sum()
    zero = bank.copy()
    zero[t] = labels == 0
    shifted = (bank & ~zero) & service
    empty = np.zeros(len(service), bool)

    def ratio(k, a, b):
        low, same, high = k
        # For a shifted donor the centers to look up move up by one peak.
        return np.log(0.25 + low @ a + same @ b) - np.log(0.25 + same @ a + high @ b)

    return np.stack(
        [
            ratio(aligned, zero, shifted),
            ratio(aligned, zero, empty),
            ratio(aligned, bank, empty),
            ratio(raw, zero, shifted),
        ]
    )


def forecast(data, t, q, labels):
    rows, base, basket, service, aligned, raw = data
    part = evidence(aligned, raw, t, labels, service)
    pred = []
    slopes = []
    for value in [None, *part]:
        u = base if value is None else np.c_[base, value]
        n = u.shape[1]
        opt = minimize(
            response.loss,
            np.zeros(n + basket.shape[1]),
            args=(u[t], basket[t], labels.astype(float), True),
            method="L-BFGS-B",
            jac=True,
            options=dict(ftol=1e-11, maxiter=1200),
        )
        assert opt.success, opt.message
        pred.append(response.logits(opt.x, u[q], basket[q], True)[0])
        if value is not None:
            slopes.append(round(float(opt.x[n - 1]), 5))
    return np.stack(pred), slopes


def panel(key, x, y, g, ids, fields):
    n = len(y)
    fold, p, _ = late_transfer.inputs(key, ids, g, n)
    removal = direct_density.price_adjustment(key, x, y, g, ids, fold, p)
    log_odds = np.full((1 + len(BANKS), n), np.nan)
    slopes = {}
    for home, data in fields.items():
        i = data[0]
        u = i[i < n]
        slopes[home] = []
        for k in np.unique(fold):
            t = np.flatnonzero(fold[u] != k)
            q = np.flatnonzero(fold[u] == k)
            assert not np.intersect1d(g[u[t]], g[u[q]]).size
            log_odds[:, u[q]], coef = forecast(data, t, q, y[u[t]])
            slopes[home].append(coef)
    valid = np.isfinite(log_odds[0])
    assert valid.sum() == sum((v[0] < n).sum() for v in fields.values())
    valid_scores = log_odds[:, valid]
    assert np.isfinite(valid_scores).all()
    d = valid_scores[1:] - valid_scores[0]
    replace = d - removal[valid]
    delta = np.vstack((0.5 * replace[0], replace[0], 0.5 * d[0], 0.5 * replace[1:]))
    out = np.tile(p, (len(ARMS), 1))
    out[:, valid] = expit(logit(p[valid]) + delta)
    raw = expit(valid_scores)
    print(
        key,
        "added",
        int(np.sum((raw[1] >= 0.5) == y[valid]) - np.sum((raw[0] >= 0.5) == y[valid])),
        "full",
        (((out >= 0.5) == y).sum(1) - ((p >= 0.5) == y).sum()).tolist(),
        flush=True,
    )
    return valid, (raw[0], raw[1:]), (p, out), slopes


def run():
    x, y, g, ids = booking3.load_manifest()
    fields = dict(inputs(x, g))
    parts = [panel(k, x, y, g, ids, fields) for k in late_transfer.PANELS]
    i = parts[0][0]
    for valid, *_ in parts:
        np.testing.assert_array_equal(valid, i)
    native, _ = sleep_propensity.assess(y[i], g[: len(y)][i], [p[1] for p in parts], BANKS)
    transfers, ok = sleep_propensity.assess(y, g, [p[2] for p in parts], ARMS)
    result = dict(
        protocol="3cf4d94b",
        panels=late_transfer.PANELS,
        order=["mean", "lower", "upper"],
        rows=int(i.sum()),
        native=native,
        transfer=transfers,
        advance=ok,
        coefficient_order=BANKS,
        slopes=[p[3] for p in parts],
        limits="Only other outer-training bookings used for the reference set. Slopes fitted jointly with registration and spending terms. Earlier density contrasts inspected. Repeated development splits.",
    )
    (REPORT / "price_anchors.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
