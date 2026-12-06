"""Calibrate the winner of a native-long versus four-model disagreement with other contexts."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.causilo_full_control_d03.run import comparison, load_test, load_validation
from experiments.causilo_joint_4096_d05.capacity_interval import forecasts
from experiments.causilo_joint_4096_d05 import run as joint
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_index_directions_d05.run import odds
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

REPORT = ROOT / "reports/causilo_disputed_capacity_d06"
METHODS = ("margins", "matched_context", "shuffled_context")


def features(tag, ids, y, center, population):
    q, _, long, sampled, short, _ = forecasts(tag, ids, y)
    m = (long >= .5) != (center[q] >= .5)
    sign = np.where(long[m] >= .5, 1., -1.)
    margins = np.abs(np.column_stack((odds(long[m]), odds(center[q[m]]))))
    offset = (margins[:, 0] - margins[:, 1]) / 2
    extra = np.column_stack([odds(v) for v in (short[m], sampled[m], population[q[m]])])
    return q[m], sign, np.column_stack((margins, extra * sign[:, None])), offset


def calibrator(x, offset, right, sign, method):
    x = x.copy()
    if method == "margins":
        x = x[:, :2]
    elif method == "shuffled_context":
        rng = np.random.default_rng(642907)
        for cls in np.unique(sign):
            i = np.flatnonzero(sign == cls)
            rank = i[np.argsort(x[i, 0], kind="stable")]
            for block in np.array_split(rank, max(1, len(rank) // 8)):
                x[block, 2:] = x[rng.permutation(block), 2:]
    mean, sd = x.mean(0), x.std(0).clip(.15)
    design = np.column_stack((np.ones(len(x)), (x - mean) / sd))

    def loss(w):
        score = offset + design @ w
        return (np.sum(np.logaddexp(0, score) - right * score) + 4 * (w @ w),
                design.T @ (expit(score) - right) + 8 * w)

    fit = minimize(loss, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    assert fit.success
    return mean, sd, fit.x


def decide(calibrators, x, offset, sign, base):
    chances = []
    for mean, sd, w in calibrators:
        z = (x[:, :len(mean)] - mean) / sd
        chances.append(expit(offset + w[0] + z @ w[1:]))
    win = np.min(chances, axis=0)
    updated = np.where(sign > 0, win, 1 - win)
    return np.where(win > .5, updated, base)


def main():
    ids, y, members, known, later = load_members()
    center = members.mean(0)
    _, pop_train, _, _ = load_validation(ids, y, known)
    _, pop_test, _ = load_test(ids, len(y))
    population = np.r_[pop_train, pop_test]
    held = np.tile(center[:len(y)], (len(METHODS), 1))
    report = dict(protocol=sha256(REPORT / "protocol.json"), folds={})
    saved = []
    for k in range(5):
        tag = f"fold{k}"
        q, sign, x, offset = features(tag, ids, y, center, population)
        target = y[q] == (sign > 0)
        groups = ids[q].astype("U4")
        third = [b for _, b in GroupKFold(3, shuffle=True, random_state=4711).split(x, groups=groups)]
        for i, method in enumerate(METHODS):
            fits = [calibrator(x[s], offset[s], target[s], sign[s], method) for s in third]
            for j, ask in enumerate(third):
                other = [f for m, f in enumerate(fits) if m != j]
                held[i, q[ask]] = decide(other, x[ask], offset[ask], sign[ask], center[q[ask]])
        half = [b for _, b in GroupKFold(2, shuffle=True, random_state=4711).split(x, groups=groups)]
        saved.append([calibrator(x[s], offset[s], target[s], sign[s], "matched_context") for s in half])
        report["folds"][tag] = dict(disagreements=len(q), native_wins=int(target.sum()),
                                    primary=comparison(y[q], center[q], held[1, q]))
    for name, mask in (("overall", known), ("later", later)):
        report[name] = {m: comparison(y[mask], center[:len(y)][mask], v[mask])
                        for m, v in zip(METHODS, held, strict=True)}
    total = report["overall"]
    report["full_fit"] = (total["matched_context"]["net"] > max(0, total["margins"]["net"],
                                                                  total["shuffled_context"]["net"])
                          and report["later"]["matched_context"]["net"] >= 0)
    if report["full_fit"] and (joint.OUT / "full.npz").exists():
        q, sign, x, offset = features("full", ids, y, center, population)
        score = center[len(y):].copy()
        score[q - len(y)] = np.median([decide(pair, x, offset, sign, center[q]) for pair in saved], axis=0)
        base = center[len(y):]
        restored = replay(base, base, score, 1., 1e-7)
        np.testing.assert_array_equal(restored >= .5, score >= .5)
        freeze(ids[len(y):], base, base, score, restored, report, version="rank_first_disputed_capacity", weight=1.)
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v["net"] for k, v in total.items()}, report["full_fit"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
