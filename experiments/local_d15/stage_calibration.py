"""Train a model on excluded orders, with all preceding fits excluding the current query fold."""

import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import curve as cv, twelvefold as tw

NAMES = ("stages", "platt", "increments")
STAGES = (*cv.replay.CHECKPOINTS, "combined")
PENALTY = 16


def inputs(y, g, ids):
    n = len(y)
    fold = tw.folds(g, n)
    old = json.loads((cv.REPORT / "combined_neighbors.json").read_text())
    paths = [
        cv.b.output_dir(False, False, seed=cv.SEED) / "replay.npz",
        cv.OUT / "replay.npz",
        tw.OUT / "replay.npz",
    ]
    source = ["c1c3435c8cadcd6a1ec6e41cb1c2f48c42c6fcbdf7296ca5425fceb0bf7e359f"]
    source += [
        json.loads((cv.REPORT / (name + ".json")).read_text())["sha256"] for name in ("sixfold", "twelvefold")
    ]
    tables = []
    for path, count, digest in zip(paths, (3, 6, 12), source, strict=True):
        assert cv.b.sha256(path) == digest
        with np.load(path) as z:
            cv.equal(z["ids"], ids[:n])
            cv.equal(z["fold"], fold % count)
            tables.append(np.column_stack([z[k] for k in cv.replay.CHECKPOINTS]))
            if count == 12:
                prior = z["previous"]
                cv.equal(((prior >= 0.5) == y).sum(1), old["correct"][-1])
                last = [prior[old["panels"].index(k)] for k in ("new", "sixfold")] + [z["combined"]]
    final = np.stack(last)
    scores = logit(np.stack([np.column_stack([a, p]) for a, p in zip(tables, last, strict=True)]))
    assert np.isfinite(scores).all()
    delta = np.diff(scores, axis=2, prepend=0.0)
    np.testing.assert_allclose(delta.sum(2), logit(final), atol=1e-12, rtol=0)
    ones = np.ones_like(final[:, :, None])
    return (
        fold,
        final,
        [
            np.concatenate([ones, delta], axis=2),
            np.concatenate([ones, scores[:, :, -1:]], axis=2),
            delta[:, :, 1:],
        ],
        source,
    )


def fit(x, offset, labels):
    def objective(beta):
        a = offset + x @ beta
        value = np.logaddexp(0.0, a).sum() - labels @ a + PENALTY * (beta @ beta) / 2
        return value, x.T @ (expit(a) - labels) + PENALTY * beta

    solved = minimize(
        objective,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options=dict(ftol=1e-14, gtol=1e-9, maxiter=200),
    )
    assert np.linalg.norm(solved.jac, np.inf) < 1e-4, solved
    return solved.x


def predict(y, g, f, final, designs, count):
    stage = 1 if count == 6 else 2
    out = np.full((len(designs), len(y)), np.nan)
    details = []
    logits = logit(final)
    for k in range(count):
        q = np.flatnonzero(f % count == k)
        t = np.flatnonzero((f % 3 == k % 3) & (f % count != k))
        assert not np.intersect1d(g[t], g[q]).size
        # Use a sixth only when it excludes the entire query and calibration set for that model.
        level = (f[t] % 6 == k % 6).astype(int)
        for j, size in enumerate((3, 6)):
            a = t[level == j]
            if not len(a):
                continue
            assert j < stage
            support = np.flatnonzero(f % size != k % size)
            assert not np.intersect1d(g[support], g[np.r_[a, q]]).size
        weights = []
        for arm, table in enumerate(designs):
            beta = fit(table[level, t], logits[level, t], y[t])
            out[arm, q] = expit(logits[stage, q] + table[stage, q] @ beta)
            weights.append(beta)
        details.append(
            dict(
                three=int((level == 0).sum()),
                six=int((level == 1).sum()),
                weights=weights[0].round(7).tolist(),
            )
        )
    assert ((out > 0) & (out < 1)).all()
    return (final[stage], out), details


def run():
    _, y, g, ids = cv.b.load_manifest()
    fold, final, designs, hashes = inputs(y, g, ids)
    pairs, details = zip(*(predict(y, g, fold, final, designs, n) for n in (6, 12)), strict=True)
    stats, ok = cv.up.sleep_propensity.assess(y, g, pairs, NAMES)
    right = (final[1:] >= 0.5) == y
    wrong = ~right.any(0)
    stable = right.all(0)
    for i, name in enumerate(NAMES):
        after = (np.stack([p[i] for _, p in pairs]) >= 0.5) == y
        delta = after.astype(int) - right
        info = stats[name]
        info.update(
            correct=after.sum(1).tolist(),
            net_by_size=delta.sum(1).tolist(),
            rescued=after[:, wrong].sum(1).tolist(),
            lost=(~after[:, stable]).sum(1).tolist(),
        )
        print(name, info, flush=True)
    main = stats[NAMES[0]]
    advance = (
        ok
        and all(min(main[k]) > 0 for k in ("net_by_size", "by_split_log_gain"))
        and all(a > b for a, b in zip(main["rescued"], main["lost"], strict=True))
    )
    report = dict(
        protocol="121da94e",
        hashes=hashes,
        calibration=details,
        terms=["intercept", *STAGES],
        counts=[6, 12],
        before=right.sum(1).tolist(),
        wrong=int(wrong.sum()),
        stable=int(stable.sum()),
        metrics=["mean", "lower", "upper"],
        results=stats,
        advance=bool(advance),
        limits="Nested calibration orders and all underlying fits exclude the query order. Development scores reuse the same labels. Correctness groups enter evaluation only.",
    )
    (cv.REPORT / "stage_calibration.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
