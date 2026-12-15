"""Match soft bill-model moments within a held query batch without accessing any outcomes."""

import json
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import root, least_squares
from threadpoolctl import threadpool_limits
from experiments.local_d15 import ticket_response as tr

fs, ps, cv = tr.fs, tr.ps, tr.cv
PROTOCOL = "ade66a26"
NAMES = ("half", "full", "all", "constant", "contrast", "free", "blend")
RATE = 0.008


def estimates(p, cell, values, check=False):
    a, b, _, m = values
    assert np.all((a <= m + 1e-12) & (m <= b + 1e-12))
    X = np.c_[b - m, m - a]
    lo = np.where(cell == 1, a, 0).clip(1e-12, 1 - 1e-12)
    hi = b.clip(1e-12, 1 - 1e-12)
    z = logit(p)
    np.testing.assert_allclose(p, np.clip(p, lo, hi), atol=1e-13, rtol=0)
    lam = RATE * len(p)

    def fit(A, free=False):
        def score(w):
            raw = expit(z + A @ w)
            value = raw if free else np.clip(raw, lo, hi)
            active = np.ones_like(raw) if free else (raw > lo) & (raw < hi)
            g = A.T @ (value - m) + lam * w
            h = (A.T * (active * raw * (1 - raw))) @ A + lam * np.eye(len(w))
            return g, h

        beta = root(score, np.zeros(A.shape[1]), jac=True, tol=1e-11).x
        assert np.max(abs(score(beta)[0])) < 1e-7
        eta = A @ beta
        if check:

            def alt(w):
                q = p / (p + (1 - p) * np.exp(-(A @ w)))
                if not free:
                    q = np.minimum(hi, np.maximum(lo, q))
                return np.sum((q - m)[:, None] * A, axis=0) + lam * w

            other = least_squares(alt, np.zeros_like(beta), xtol=1e-13, gtol=1e-13, ftol=1e-13).x
            np.testing.assert_allclose(beta, other, atol=1e-8, rtol=0)

        def predict(step):
            q = tr.shift(p, step * eta)
            return q if free else np.clip(q, lo, hi)

        return predict(0.5), predict(1.0), beta

    first, full, beta = fit(X)
    result = np.stack(
        [
            first,
            full,
            fit(np.c_[X, a, 1 - b])[0],
            fit(np.ones((len(p), 1)))[0],
            fit((X[:, 1:] - X[:, :1]))[0],
            fit(X, True)[0],
            (0.75 * p + 0.25 * m).clip(1e-12, 1 - 1e-12),
        ]
    )
    before = (p - m) @ X
    after = (full - m) @ X
    np.testing.assert_allclose(after, -lam * beta, atol=1e-7, rtol=0)
    return result, np.r_[beta, before, after]


def panel(cell, idx, values, r, tags, check=False):
    out = np.tile(r, (len(NAMES), 1))
    stats = []
    seen = np.zeros(len(idx), bool)
    for k in np.unique(tags):
        v = tags == k
        q = idx[v]
        assert not seen[v].any()
        seen[v] = True
        out[:, q], row = estimates(r[q], cell[q], values[:, v], check)
        if check:
            c = np.arange(len(q) - 1, -1, -1)
            reverse = estimates(r[q[c]], cell[q[c]], values[:, v][:, c])[0]
            np.testing.assert_allclose(out[:, q[c]], reverse, rtol=0, atol=2e-11)
            check = False
        stats.append(row.round(7).tolist())
    assert seen.all() and ((out > 0) & (out < 1)).all()
    return out, stats


def run():
    args, cell, panels, folds, ref, sources, z = fs.references()
    x, y, g, ids = args
    n = len(y)
    i = z["paid"]
    cv.equal(i, z["rows"][z["rows"] < n])
    _, first, inv = np.unique(g[:n], return_index=True, return_inverse=True)
    cv.equal(folds[:, first][:, inv], folds)
    pieces = []
    fits = {}
    for j, (name, f, r) in enumerate(zip(panels, folds, ref, strict=True)):
        out, fits[name] = panel(cell, i, z["dev"][1, j], r, f[i], True)
        pieces.append((r, out))
        print(name, ps.po.paired(y, slice(None), r, out[0]), flush=True)
    base = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    sel = z["rows"] >= n
    test = z["rows"][sel]
    trial, fits["formal"] = panel(cell, test, z["full"][1][:, sel], base, np.zeros(len(test), int), True)
    result = tr.assess(args, cell, panels, folds, ref, z, pieces, NAMES)
    result.update(
        protocol=PROTOCOL,
        methods=NAMES,
        panels=panels,
        sources=sources,
        penalty_rate=RATE,
        eligible=[len(i), len(test)],
        main_fit_columns=["beta_low", "beta_high", "before_low", "before_high", "after_low", "after_high"],
        fits=fits,
        formal=tr.formal(base[n:], trial[:, n:], z),
        limits="Held batches use only predictions from matching training orders. Labels are used for metrics after calibration. Shared development data inspired the moments.",
    )
    print(result["formal"], fits["formal"], flush=True)
    (cv.REPORT / "bill_moments.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
