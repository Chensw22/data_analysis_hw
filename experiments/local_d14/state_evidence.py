"""Update training-order reference prices using the outcomes' conditional likelihood ratios."""

import json
import numpy as np
from scipy.special import expit, logit, log_expit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import age_transfer, peer_prices, pooled_states as ps
from experiments.local_d14.pooled_states import ap, REPORT

ARMS = ("half", "full", "once", "shuffled")


def sources(x, g, rows):
    covered = []
    for h, i, L, w, a, r, service in ap.inputs(x, g):
        ok = np.isin(i, rows)
        z = (L - ap.AGE[h, a] - ap.ROUTE[h, r])[ok]
        ordinal = np.searchsorted(rows, i[ok])
        np.testing.assert_array_equal(rows[ordinal], i[ok])
        group = g[i[ok]]
        peak = ap.PEAK[h]
        K = peer_prices.kernels(group, z, w[ok], peak)
        covered.extend(ordinal)
        yield ordinal, (group, service[ok], K, z, peak)
    np.testing.assert_array_equal(sorted(covered), np.arange(len(rows)))


def posterior(field, t, q, prior, ratio, lo, hi, labels, rng):
    g, service, mat, z, peak = field
    assert not np.intersect1d(g[t], g[q]).size
    # Across all iterations only t is ever used as a source.
    low, same, high = [m[:, t] for m in mat]
    n = len(t) - np.bincount(g[t], minlength=g.max() + 1)[g]
    arg = (z[:, None] - [0.0, peak] - z[t].mean()) / 700
    broad = 0.05 * np.exp(-0.5 * arg**2) / (700 * np.sqrt(2 * np.pi))
    shuffled = labels.copy()
    for flag in (False, True):
        m = service[t] == flag
        shuffled[m] = rng.permutation(shuffled[m])
    sign = 2.0 * np.c_[labels, shuffled] - 1.0
    evidence = log_expit(sign * hi[t, None]) - log_expit(sign * lo[t, None])
    offset = prior[t, None] + np.c_[np.zeros(len(t)), evidence]
    prob = expit(offset + ratio[t, None])

    def inferred():
        a = 0.95 * (same @ (1 - prob) + high @ prob) / n[:, None] + broad[:, 0, None]
        b = 0.95 * (low @ (1 - prob) + same @ prob) / n[:, None] + broad[:, 1, None]
        return np.log(b / a)

    for k in range(13):
        density = inferred()
        if k == 0:
            once = density[q, 1] - density[q, 0]
        if k < 12:
            prob = 0.5 * (prob + expit(offset + density[t]))
    new, placebo = (density[q, 1:] - density[q, :1]).T
    return np.stack((0.5 * new, new, 0.5 * once, 0.5 * placebo))


def fit_fold(fields, arrays, t, q, y, rng):
    _, _, prior, ratio = arrays
    b, X, Z = ps.coefficients(arrays, t, y, "joint")
    lo = X @ b[: X.shape[1]]
    hi = lo + 3 * b[-1]
    gate = prior + Z @ b[X.shape[1] : -1]
    update = np.full((len(ARMS), len(q)), np.nan)
    for ix, field in fields:
        a, h = np.flatnonzero(np.isin(ix, t)), np.flatnonzero(np.isin(ix, q))
        it, iq = np.searchsorted(t, ix[a]), np.searchsorted(q, ix[h])
        np.testing.assert_array_equal(t[it], ix[a])
        np.testing.assert_array_equal(q[iq], ix[h])
        update[:, iq] = posterior(field, a, h, gate[ix], ratio[ix], lo[ix], hi[ix], y[it], rng)
    assert np.isfinite(update).all()
    weight = expit(gate[q] + ratio[q] + np.vstack((np.zeros(len(q)), update)))
    return expit(lo[q]) * (1 - weight) + expit(hi[q]) * weight


def run():
    x, y, g, ids, base = age_transfer.inputs()
    n = len(y)
    rows, arrays = ps.design(x, g)
    fields = list(sources(x, g, rows))
    i = rows[rows < n]
    assert len(i) == 4232
    original = json.loads((REPORT / "pooled_states.json").read_text())
    native, full = [], []
    rng = np.random.default_rng(20270203)
    for key, p in zip(age_transfer.up.PANELS, base, strict=True):
        fold = ps.late_transfer.inputs(key, ids, g, n)[0][i]
        out = np.full((1 + len(ARMS), len(i)), np.nan)
        for k in np.unique(fold):
            t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            assert not np.intersect1d(g[i[t]], g[i[q]]).size
            out[:, q] = fit_fold(fields, arrays, t, q, y[i[t]], rng)
        assert np.isfinite(logit(out)).all()
        first = out[0]
        assert ((first >= 0.5) == y[i]).sum() == original["correct"][original["panels"].index(key)][0]
        native.append((first, out[1:]))
        transfer = np.tile(p, (len(ARMS), 1))
        transfer[:, i] = expit(logit(p[i]) + (logit(out[1:]) - logit(first)))
        full.append((p, transfer))
    small, _ = ps.sleep_propensity.assess(y[i], g[i], native, ARMS)
    all_rows, ok = ps.sleep_propensity.assess(y, g, full, ARMS)
    decisions = small["half"]
    ok = ok and decisions["net"][0] > 0 and decisions["log_gain"][0] > 0
    d = dict(
        protocol="91346b38",
        panels=age_transfer.up.PANELS,
        order=["mean", "lower", "upper"],
        native=small,
        complete=all_rows,
        advance=bool(ok),
        limits="Shared development labels. Only outer training orders are donors for outcome updates.",
    )
    (REPORT / "state_evidence.json").write_text(json.dumps(d, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
