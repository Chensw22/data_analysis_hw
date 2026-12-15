"""Reconstruct the two tied, post-hoc scores and check dependence on individual folds."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import ticket_response as tr

fs, ps, cv, nr, tp, be = tr.fs, tr.ps, tr.cv, tr.nr, tr.tp, tr.be
PROTOCOL = "34490d98"
NAMES = ("peers", "paid")


def refit(args, cell, panels, folds, base, sources, old):
    x, y, g, ids = args
    n = len(y)
    fields = tr.evidence(args, sources)[1][0]
    X = np.column_stack((be.inputs(x, g)[0], x.CabinNumber, x.Side.eq("S").fillna(False).to_numpy(float)))
    scores = np.full((2, *base.shape), np.nan)
    for j, (key, f) in enumerate(zip(panels, folds, strict=True)):
        for k in np.unique(f):
            t, q = np.flatnonzero(f != k), np.flatnonzero(f == k)
            assert not np.intersect1d(g[t], g[q]).size
            p = be.inner_teacher(X, g, y, t)[t]
            s = np.sqrt(p * (1 - p))
            for i, D in enumerate((fields[:, 1:], fields)):
                H = np.vstack([s[:, None] * D[t], 4 * np.eye(D.shape[1])])
                b = np.r_[(y[t] - p) / s, np.zeros(D.shape[1])]
                w = np.linalg.lstsq(H, b, rcond=None)[0]
                if i:
                    np.testing.assert_allclose(w, old["main_coefficients"][key][k], rtol=0, atol=5.01e-8)
                a = base[j, q]
                factor = np.exp(0.5 * (D[q] @ w))
                if i:
                    factor[cell[q] >= 4] = 1
                scores[i, j, q] = a * factor / (1 - a + a * factor)
        print(key, ((scores[:, j] >= 0.5) == y).sum(1), flush=True)
    assert np.isfinite(scores).all()
    cv.equal(scores[1, :, cell[:n] >= 4].T, base[:, cell[:n] >= 4])
    return np.concatenate([base[None], scores])


def run():
    args, cell, panels, folds, ref, sources, z = fs.references()
    x, y, g, ids = args
    n = len(y)
    old = fs.rb.report("ticket_response")
    assert old["protocol"] == tr.PROTOCOL
    base = tp.recalculate(args, cell, panels, folds, ref, z, fs.rb.report("threshold_dependence"))[0][4]
    bank = refit(args, cell, panels, folds, base, sources, old)
    near = nr.neighbors(x, g, cell, n)
    w, drop, _ = nr.weights(folds, g, near, n)
    local = []
    other = []
    for model in bank:
        pay, check, outside, err, truth, digest = tp.pp.verify(ids, g, cell, folds, near, w[:, 0], model)
        cv.equal(truth, y)
        local.append(check)
        other.append(np.where(pay, outside, model[0]))
    sources["official_training"] = digest

    def pool(weight):
        return np.where(pay, np.einsum("ijk,kj->ik", bank, weight), bank[:, 0])

    local = np.stack(local)
    other = np.stack(other)
    np.testing.assert_allclose(local, pool(w[:, 0]), atol=1e-11, rtol=0)
    cv.equal(local >= 0.5, pool(w[:, 0]) >= 0.5)
    cv.equal(((local >= 0.5) == y).sum(1), [7541, 7543, 7543])
    uniform = pool(w[:, 4])
    omitted = np.stack([pool(drop[:, j]) for j in range(len(panels))] + [other])
    intervals, _ = cv.up.sleep_propensity.assess(y, g[:n], [(local[0], local[1:])], NAMES)
    changes = ((local[1:] >= 0.5) == y).astype(int) - ((local[0] >= 0.5) == y)
    omitted_change = ((omitted[:, 1:] >= 0.5) == y).astype(int) - ((omitted[:, :1] >= 0.5) == y)
    shared = ((ref >= 0.5) != y).sum(0)
    summary = {}

    def pairs(a, i):
        return ps.po.paired(y, slice(None), a[0], a[i + 1])

    for i, key in enumerate(NAMES):
        record = pairs(local, i)
        assert record == old["pooled"]["perfect"][key]
        u = pairs(uniform, i)
        d = changes[i]
        keep = omitted_change[:, i]
        stable = int(((d == 1) & (keep == 1).all(0)).sum())
        good = stable == record["fixed"] and u["net"] > 0 and intervals[key]["net"][1] > 0
        summary[key] = dict(
            verified=record,
            uniform=u,
            ci=intervals[key],
            shared_repairs=int(((d > 0) & (shared == 9)).sum()),
            shared_harms=int(((d < 0) & (shared == 0)).sum()),
            stable_repairs=stable,
            stable_harms=int(((d == -1) & (keep == -1).all(0)).sum()),
            changes_by_original_misses=np.bincount(shared[d != 0], minlength=10).tolist(),
            omission_net=keep.sum(1).tolist(),
            retained_repairs=((d > 0) & (keep > 0)).sum(1).tolist(),
            supported=bool(good),
        )
    result = dict(
        protocol=PROTOCOL,
        sources=sources,
        omitted=[*panels, "new_sixfold_twelvefold"],
        methods=summary,
        weight_error=err,
        common_repairs=int((changes == 1).all(0).sum()),
        common_harms=int((changes == -1).all(0).sum()),
        remaining=int(np.ceil(0.98 * n) - 7543),
        limits="Post-selection robustness check on the same development labels. No new holdout.",
    )
    print(summary, result["common_repairs"], result["common_harms"])
    (cv.REPORT / "ticket_pool.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
