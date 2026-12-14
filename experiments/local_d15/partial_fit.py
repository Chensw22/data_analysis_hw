"""Can marginal likelihood on incomplete bills help the passengers with known bills?"""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import linear_location as lin, partial_charge as pc

SIZES = (32, 64, 1)
NAMES = ("joint", "fine", "median")


def expand(arrays, design, fees, size):
    A, B, R, S, Z, V = arrays
    paid, space, context, service, donors = design
    pick = np.full((len(paid), size), -1)
    charge = np.empty_like(pick, dtype=float)
    quantiles = (np.arange(size) + 0.5) / size
    for h, (donor, q, w, _, cost) in enumerate(donors):
        total, _ = pc.di.joint_prices.amounts(fees[donor], pc.di.missing_share.ALPHA[h], True)
        order = np.argsort(total, kind="stable")
        cdf = np.cumsum(w[0][:, order], axis=1)
        np.testing.assert_allclose(cdf[:, -1], 1.0)
        chosen = order[np.array([np.searchsorted(row, quantiles) for row in cdf])]
        pick[q] = donor[chosen]
        charge[q] = np.take_along_axis(cost, chosen, axis=1)
    assert (pick >= 0).all()
    who = np.repeat(np.arange(len(paid)), size)
    filled = paid[who]
    filled[np.arange(len(filled)), service[who] - 5] = 3 * charge.ravel() / 1000
    info = np.c_[context[who], Z[pick.ravel(), -2:]]
    return (
        np.vstack([A, filled]),
        B,
        np.vstack([R, space[who]]),
        S,
        np.vstack([Z, info]),
        np.r_[V, V[pick.ravel()]],
    )


def fit_all(arrays, augmented, t, labels, available, observed):
    blank = np.empty(0, int)
    ref = lin.coefficients(t, blank, arrays, labels, blank, "separate")
    yield ref
    for m, aug in zip(SIZES, augmented, strict=True):
        suffix = len(arrays[0]) + np.flatnonzero(np.repeat(available, m))
        y = np.r_[labels, np.repeat(observed, m)]
        yield lin.coefficients(
            np.r_[t, suffix], blank, aug, y, blank, "separate", initial=ref, grouped=(len(t), m)
        )


def run():
    x, y, g, ids, base = lin.cv.at.inputs()
    data, bank, rows, service = pc.inputs(x, g)
    pay, _, arrays = lin.design(x, g, ids)
    lin.cv.equal(pay, bank)
    n = len(y)
    full = pay[pay < n]
    query = rows[rows < n]
    assert len(full) == 3200 and len(query) == 368
    lin.cv.equal(full, pay[: len(full)])
    both = np.r_[full, query]
    design = pc.partial_design(x, g, data, pay, query, service)
    aug = [expand(arrays, design, data[0][pay], m) for m in SIZES]
    reference = json.loads((lin.cv.REPORT / "partial_charge.json").read_text())["totals"]
    parts = []
    totals = {}
    for key, f, base_p in lin.panels(y, g, ids, base):
        out = np.full((1 + len(SIZES), len(both)), np.nan)
        for k in np.unique(f):
            t = np.flatnonzero(f[full] != k)
            held = np.flatnonzero(f[full] == k)
            ask = f[query] == k
            assert not np.intersect1d(g[both[f[both] == k]], g[both[f[both] != k]]).size
            params = fit_all(arrays, aug, t, y[full[t]], ~ask, y[query[~ask]])
            for a, beta in enumerate(params):
                known, missing = pc.predict(beta, arrays, held, design, ask, base_p[query])
                out[a, held] = known
                out[a, len(full) + np.flatnonzero(ask)] = missing[0]
        assert np.isfinite(out).all()
        mix = 0.75 * base_p[both] + 0.25 * out
        parts.append((mix[0], mix[1:]))
        good = (mix >= 0.5) == y[both]
        keep = np.ones(n, bool)
        keep[both] = False
        counts = good.sum(1) + ((base_p[keep] >= 0.5) == y[keep]).sum()
        assert counts[0] == reference[key]["both"]
        totals[key] = dict(
            correct=counts.tolist(),
            complete=good[:, : len(full)].sum(1).tolist(),
            partial=good[:, len(full) :].sum(1).tolist(),
            flips_32_vs_64=int((good[1] != good[2]).sum()),
            max_probability_gap=float(abs(mix[1] - mix[2]).max()),
        )
        print(key, totals[key], flush=True)

    def compare(items, idx):
        panel = [(b[idx], a[:, idx]) for b, a in items]
        return lin.cv.up.sleep_propensity.assess(y[both[idx]], g[both[idx]], panel, NAMES)

    full_earlier, passed = compare(parts[:-1], slice(None, len(full)))
    full_last, _ = compare(parts[-1:], slice(None, len(full)))
    both_earlier, _ = compare(parts[:-1], slice(None))
    both_last, _ = compare(parts[-1:], slice(None))
    required = [full_last["joint"]] + [scores[a] for scores in (both_earlier, both_last) for a in NAMES[:2]]
    advance = passed and all(row[metric][0] > 0 for row in required for metric in ("net", "log_gain"))
    stats = dict(
        protocol="a6ef46c1",
        methods=["complete_fit", *NAMES],
        points=SIZES,
        totals=totals,
        order=["mean", "lower", "upper"],
        complete=dict(previous=full_earlier, sixfold=full_last),
        both=dict(previous=both_earlier, sixfold=both_last),
        advance=bool(advance),
        limits="Repeated development splits. Only response coefficients use training labels. Scenario weights depend only on available features.",
    )
    (lin.cv.REPORT / "partial_fit.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
