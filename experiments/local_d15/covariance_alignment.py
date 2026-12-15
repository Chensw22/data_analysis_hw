"""Decompose a fixed correction into its direction, alignment with a refit and finite-step cost."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import booking_covariance as bc
from experiments.local_d15.booking_covariance import cv, sc

PROTOCOL = "1c5d18a8"
NAMES = ("adaptive", "fixed")


def pieces(x, y, g, ids, f, p, old):
    result = np.full((2, 2, len(bc.KERNELS), len(y)), np.nan)
    for j in range(3):
        i = np.flatnonzero(f % 3 == j)
        assert not np.intersect1d(g[i], g[: len(y)][f % 3 != j]).size
        K = bc.kernels(x.iloc[i], g[i], ids[i], p[i])
        for u, m in enumerate((6, 12)):
            for k in range(j, m, 3):
                t, q = np.flatnonzero(f[i] % m != k), np.flatnonzero(f[i] % m == k)
                assert not np.intersect1d(g[i[t]], g[i[q]]).size
                cv.equal(i[q], np.flatnonzero(f % m == k))
                r = y[i[t]] - p[i[t]]
                w = p[i[t]] * (1 - p[i[t]])
                beta = bc.moments(K, t, g[i], r, w)
                saved = next(z for z in old["weights"][str(m)] if z["fold"] == k)
                cv.equal(beta[0].round(7), saved["coefficients"])
                for a, b in enumerate(beta[[0, 2]]):
                    result[a, u][:, i[q]] = bc.transfer(K, t, q, b, r, w, by_view=True)
        del K
        print(j, flush=True)
    assert np.isfinite(result).all()
    return result


def joint(y, g, final, delta):
    score = delta * (y - final[1:])[:, None, :]
    per = score.mean(0)
    _, ids = np.unique(g[: len(y)], return_inverse=True)
    sums = np.stack([np.bincount(ids, weights=a) for a in per], axis=1)
    rng = np.random.default_rng(20270319)
    draws = []
    for _ in range(100):
        count = np.stack(
            [np.bincount(ix, minlength=len(sums)) for ix in rng.integers(len(sums), size=(100, len(sums)))]
        )
        draws.append(count @ sums)
    interval = np.quantile(np.vstack(draws), [0.025, 0.975], axis=0)
    passed = (interval[0] > 0) & (score.sum(2) > 0).all(0)
    return dict(
        after=np.stack([per.sum(1), *interval], axis=1).round(5).tolist(),
        selected=[key for key, b in zip(bc.KERNELS, passed, strict=True) if b],
    )


def describe(y, p, ref, delta, mask):
    z = delta[:, mask]
    a = p[mask]
    b = ref[mask]
    labels = y[mask]
    d = z.sum(0)
    initial = z @ (labels - a)
    shift = z @ (b - a)
    after = z @ (labels - b)
    np.testing.assert_allclose(initial - shift, after, rtol=0, atol=1e-10)

    def step(v):
        eta = logit(v)
        raised = expit(eta + d)
        gain = labels * d - np.logaddexp(0, eta + d) + np.logaddexp(0, eta)
        loss = d * (labels - v) - gain
        assert loss.min() > -1.0e-12
        check = np.log(np.where(labels, raised, 1 - raised) / np.where(labels, v, 1 - v))
        np.testing.assert_allclose(gain, check, rtol=0, atol=1.0e-10)
        net = int(((raised >= 0.5) == labels).sum() - ((v >= 0.5) == labels).sum())
        return dict(
            first=round(float(d @ (labels - v)), 6),
            step_cost=round(float(loss.sum()), 6),
            actual=round(float(gain.sum()), 6),
            net=net,
        )

    return dict(
        n=len(labels),
        small=step(a),
        refit=step(b),
        alignment=round(float(shift.sum()), 6),
        by_view=np.stack([initial, shift, after], axis=1).round(6).tolist(),
    )


def run():
    x, y, g, ids = cv.b.load_manifest()
    f, final, _, hashes = sc.inputs(y, g, ids)
    old = json.loads((cv.REPORT / "booking_covariance.json").read_text())
    assert old["sources"] == hashes
    values = pieces(x, y, g, ids, f, final[0], old)
    results = {}
    for key, parts in zip(NAMES, values, strict=True):
        rec = joint(y, g, final, parts)
        for u, m in enumerate((6, 12)):
            ref = final[u + 1]
            tail = (ref <= 0.3) | (ref >= 0.7)
            info = {
                name: describe(y, final[0], ref, parts[u], mask)
                for name, mask in (("all", np.ones(len(y), bool)), ("middle", ~tail), ("tail", tail))
            }
            for base in ("small", "refit"):
                for k, v in info["all"][base].items():
                    assert abs(v - info["middle"][base][k] - info["tail"][base][k]) < 2.0e-6
            a = info["all"]
            assert a["refit"]["net"] == old["stats"][key]["net_by_split"][u]
            np.testing.assert_allclose(
                a["refit"]["actual"], old["stats"][key]["by_split_log_gain"][u], atol=5.1e-5, rtol=0
            )
            rec[m] = info
            print(key, m, a["small"], a["alignment"], a["refit"], rec["selected"], flush=True)
        results[key] = rec
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        kernels=bc.KERNELS,
        columns=["original_score", "alignment", "refit_score"],
        interval=["mean", "lower", "upper"],
        results=results,
        limits="These are diagnostics of the same development predictions. Only the fixed calibration corrections use training outcomes. Query outcomes enter scoring only.",
    )
    (cv.REPORT / "covariance_alignment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
