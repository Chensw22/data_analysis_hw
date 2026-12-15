"""Separate changes of overall risk from ranking within a similar held-out risk level."""

import json
import numpy as np
from scipy.optimize import root
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from experiments.local_d15 import state_fraction as sf

bm, fs, tr, ps, cv = sf.bm, sf.fs, sf.tr, sf.ps, sf.cv
PROTOCOL = "075286cd"
NAMES = ("spline", "mean", "linear", "sides", "deciles", "region", "full", "weighted", "original")


def estimate(p, cell, values, rho):
    a, b, _, m = values
    X = np.c_[b - m, m - a]
    w = p * (1 - p)
    B = np.c_[np.ones(len(p)), p]
    piece = np.c_[B, np.maximum(0, p[:, None] - [0.25, 0.5, 0.75])]
    sides = np.c_[B, B * (p[:, None] >= 0.5)]
    deck = np.column_stack([B * (cell[:, None] == k) for k in range(3)])
    bins = np.eye(10)[(p * 10).astype(int)]
    low = np.where(cell == 1, a, 0).clip(1e-12, 1 - 1e-12)
    high = b.clip(1e-12, 1 - 1e-12)

    def residual(D):
        scale = np.sqrt(w)[:, None]
        T = X - D @ np.linalg.lstsq(scale * D, scale * X, rcond=1.0e-10)[0]
        assert np.abs(D.T @ (w[:, None] * T)).max() < 1e-9
        return T

    def transform(d):
        return tr.shift(p, d).clip(low, high)

    def step(U):
        def score(beta):
            return U.T @ (transform(U @ beta) - m) + bm.RATE * len(p) * beta

        beta = root(score, np.zeros(2), tol=1.0e-11).x
        assert np.abs(score(beta)).max() < 1e-8
        return 0.5 * (U @ beta)

    results = [step(residual(D)) for D in (piece, B[:, :1], B, sides, bins, deck)]
    half = results[0]
    out = transform(np.stack([*results, 2 * half, rho * half, step(X)]))
    np.testing.assert_allclose(out[-1], bm.estimates(p, cell, values)[0][0], atol=1e-11, rtol=0)
    return out


def panel(r, i, f, values, cell, complete):
    rho = sf.ratio(values, complete)
    out = np.tile(r, (len(NAMES), 1))
    for k in np.unique(f):
        mask = f == k
        q = i[mask]
        out[:, q] = estimate(r[q], cell[q], values[:, mask], rho[mask])
    assert ((out > 0) & (out < 1)).all()
    return out


def ranking(y, r, out, i, f):
    def pairs(sel):
        total = 0
        wins = np.zeros(1 + len(out))
        for k in np.unique(f):
            q = i[sel & (f == k)]
            active = y[q] == 1
            n = active.sum()
            total += n * (len(q) - n)
            pred = np.vstack([r[q], out[:, q]])
            wins += rankdata(pred, axis=1)[:, active].sum(1) - n * (n + 1) * 0.5
            pos, neg = pred[:2, active], pred[:2, ~active]
            direct = np.array(
                [
                    np.searchsorted(np.sort(b), a, side=s).sum()
                    for a, b in zip(pos, neg, strict=True)
                    for s in ("left", "right")
                ]
            )
            cv.equal(
                direct.reshape(2, 2).mean(1), rankdata(pred[:2], axis=1)[:, active].sum(1) - n * (n + 1) * 0.5
            )
        return dict(
            pairs=int(total),
            baseline=wins[0] / total,
            change=((wins[1:] - wins[0]) / total).round(8).tolist(),
        )

    return dict(all=pairs(np.ones(len(i), bool)), central=pairs(np.abs(r[i] - 0.5) <= 0.15))


def run():
    args, cell, panels, folds, ref, sources, z = fs.references()
    x, y, g, ids = args
    n = len(y)
    pay = ps.lin.design(x, g, ids)[0]
    i = z["paid"]
    comp = np.isin(i, pay)
    parts = []
    auc = {}
    for j, (name, f, r) in enumerate(zip(panels, folds, ref, strict=True)):
        out = panel(r, i, f[i], z["dev"][1, j], cell, comp)
        parts.append((r, out))
        auc[name] = ranking(y, r, out, i, f[i])
        print(name, ps.po.paired(y, slice(None), r, out[0]), flush=True)
    r = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    sel = z["rows"] >= n
    ask = z["rows"][sel]
    test = panel(r, ask, np.zeros(len(ask), int), z["full"][1][:, sel], cell, np.isin(ask, pay))
    result = tr.assess(args, cell, panels, folds, ref, z, parts, NAMES)
    old = fs.rb.report("bill_moments")
    assert old["protocol"] == bm.PROTOCOL
    for k in ("order", "block", "shared"):
        assert result[k]["original"] == old[k]["half"]
    formal = tr.formal(r[n:], test[:, n:], z)
    for k, v in formal.items():
        cv.equal(v[-1], old["formal"][k][0])
    result.update(
        protocol=PROTOCOL,
        methods=NAMES,
        panels=panels,
        sources=sources,
        auc=auc,
        formal=formal,
        limits="Only held-out forecasts enter each projection. Comparisons within the same fold. The orthogonality condition applies before clipping at first order. Reused development splits.",
    )
    (cv.REPORT / "within_risk.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
