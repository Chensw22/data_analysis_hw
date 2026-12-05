"""Refit a frozen forest's leaf values on separate training bookings in both directions."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.lookahead_boost_d05.run import (
    ART,
    OUT,
    REPORT,
    STEPS,
    PENALTY,
    choose,
    comparison,
    cut_library,
    data,
    design,
    freeze,
    leaves,
    load_booking_conformity,
    replay,
)


def tree_basis(cuts, rows, grow, y):
    rng = np.random.default_rng(441)
    local_y = y[rows[grow]]
    score = np.full(len(rows), logit((local_y.sum() + 0.5) / (len(grow) + 1)))
    columns = np.empty((len(rows), STEPS), int)
    for i in range(STEPS):
        cols = rng.choice(cuts.shape[1], min(40, cuts.shape[1]), replace=False)
        full = cuts[np.ix_(rows, cols)]
        p = expit(score[grow])
        g = local_y - p
        h = p * (1 - p)
        tree = choose(np.ascontiguousarray(full[grow], dtype=float), g, h, True)
        leaf = leaves(full, tree)
        grad = np.bincount(leaf[grow], weights=g, minlength=4)
        curvature = np.bincount(leaf[grow], weights=h, minlength=4)
        score += 0.08 * (grad / (curvature + PENALTY))[leaf]
        columns[:, i] = 4 * i + leaf
    design = csr_matrix(
        (np.ones(columns.size), columns.ravel(), np.arange(len(rows) + 1) * STEPS),
        shape=(len(rows), 4 * STEPS),
    )
    return score, design


def refit(base, matrix, training, y, query):
    x = matrix[training]
    offset = base[training]

    def objective(change):
        eta = offset + x @ change
        return np.sum(np.logaddexp(0, eta) - y * eta) + 16 * (change @ change), x.T @ (
            expit(eta) - y
        ) + 32 * change

    result = minimize(
        objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 700, "ftol": 1e-11}
    )
    assert result.success, result.message
    return base[query] + matrix[query] @ result.x


def forecast(tag, t, q, ids, y, groups, frame, size):
    rows = np.r_[t, q]
    test = np.arange(len(t), len(rows))
    rng = np.random.default_rng(441)
    a, b = np.array_split(rng.permutation(np.unique(groups[t])), 2)
    a, b = [np.flatnonzero(np.isin(groups[t], v)) for v in (a, b)]
    assert not set(groups[t[a]]).intersection(groups[t[b]]) and not set(groups[t]).intersection(groups[q])
    outputs = []
    for role, (grow, est) in enumerate(((a, b), (b, a))):
        path = OUT / f"{tag}_honest_{role}.npz"
        if not path.exists():
            cuts = cut_library(design(frame, t[grow], size), t[grow])
            base, x = tree_basis(cuts, rows, grow, y)
            values = [
                base[test],
                refit(base, x, grow, y[t[grow]], test),
                refit(base, x, est, y[t[est]], test),
            ]
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, ids=ids[q], grow=ids[t[grow]], est=ids[t[est]], logits=values)
            tmp.replace(path)
        with np.load(path) as z:
            for key, v in (("ids", ids[q]), ("grow", ids[t[grow]]), ("est", ids[t[est]])):
                np.testing.assert_array_equal(z[key], v)
            outputs.append(z["logits"])
    return expit(np.mean(outputs, axis=0))


def main():
    ids, y, best, known, later = load_booking_conformity()
    frame, groups, size, *_ = data(ids)
    n = len(y)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        fold, held = z["folds"][0, :n], z["reserved"][:n]
    report = dict(
        reference=59376537,
        folds={},
        method="Split the outer training bookings in two. Grow an entire 160-step two-level lookahead forest on the first half. Hold every tree and predicate fixed and jointly refit its leaf-logit corrections on the second half, with a ridge penalty of 16 times the squared coefficient norm around the original predictions. Compare identical refitting on the structure-learning half. Swap the two booking sets, average the two directional logits, and transfer one quarter of the disjoint-versus-same estimation effect.",
        gate="Require five-fold gains for independent versus same-booking refit, for independent versus original native forecast, and for transfer versus the scored incumbent. Require nonnegative late transfer or three improving folds.",
    )
    oof = np.full((4, n), np.nan)
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        t = np.arange(n) if k == "full" else np.flatnonzero(~held & (fold != k))
        q = np.arange(n, len(ids)) if k == "full" else np.flatnonzero(known & (fold == k))
        base, self_fit, independent = forecast(tag, t, q, ids, y, groups, frame, size)
        score = replay(best[q], self_fit, independent, 0.25, 1e-7)
        if k == "full":
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            report["test_changes"] = int(((score >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(
                ids[q],
                best[q],
                self_fit,
                independent,
                score,
                report,
                version="rank_first_independent_leaf_refit",
                weight=0.25,
            )
            return
        oof[:, q] = [score, base, self_fit, independent]
        report["folds"][k] = comparison(y[q], best[q], score)
        print(tag, report["folds"][k]["net"], flush=True)
        if k == 3:
            np.testing.assert_array_equal(np.isfinite(oof[0]), known)
            report["all"] = comparison(y[known], best[:n][known], oof[0, known])
            report["original"] = comparison(y[known], oof[1, known], oof[3, known])
            report["self_fit"] = comparison(y[known], oof[2, known], oof[3, known])
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            gains = [report[s]["net"] for s in ("all", "original", "self_fit")]
            ok = min(gains) > 0 and (
                report["later"]["net"] >= 0 or sum(f["net"] > 0 for f in report["folds"].values()) >= 3
            )
            report["status"] = "eligible" if ok else "retired"
            (REPORT / "honest.json").write_text(json.dumps(report, indent=2) + "\n")
            print(report["status"], gains, report["later"]["net"], flush=True)
            if not ok:
                return


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
