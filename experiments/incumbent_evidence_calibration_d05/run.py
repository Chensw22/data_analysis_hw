"""Calibrate the interaction evidence directly against held predictions of the scored reference."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.conditional_score_copula_d05.run import correction
from experiments.receipt_heterogeneity_d05.evaluate import forecast as service, groups_for_report, odds
from experiments.receipt_pair_density_d05.interaction import forecast as tree
from experiments.tabicl_receipt_auth_d05.evaluate import forecast as foundation
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

REPORT = ROOT / "reports/incumbent_evidence_calibration_d05"
OUT = ART / REPORT.name


def evidence(tag, ids, y, t, q):
    copula = correction(tag, ids, y, q, "pooled", 0)[0]
    a, b = service(tag, ids, y, t, q)
    c, d = foundation(tag, ids, y, t, q)
    e, g, *_ = tree(tag, ids, y, t, q)
    return np.column_stack([copula, odds(b[0, 0]) - odds(a), odds(d[0, 0]) - odds(c), odds(g[0]) - odds(e)])


def fit(x, offset, y, weights=None):
    if weights is None:
        weights = np.ones(len(y))
    penalty = np.full(x.shape[1], 32.0)
    penalty[0] = 1.0

    def objective(w):
        pred = offset + x @ w
        loss = weights @ (np.logaddexp(0, pred) - y * pred) + 0.5 * penalty @ w**2
        grad = x.T @ (weights * (expit(pred) - y)) + penalty * w
        return loss, grad

    res = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    assert res.success, res.message
    return res.x


def readout(p, x, y, pq, xq, weights=None):
    offset, target = odds(p), odds(pq)
    sd = max(offset.std(), 0.02)
    base = np.c_[np.ones(len(p)), (offset - offset.mean()) / sd]
    qb = np.c_[np.ones(len(pq)), (target - offset.mean()) / sd]
    proj = np.linalg.lstsq(base, x, rcond=None)[0]
    resid = x - base @ proj
    scale = resid.std(0).clip(0.02)
    resid /= scale
    rq = (xq - qb @ proj) / scale
    define = fit(base, offset, y, weights)
    row = np.arange(len(p))
    bins = (p >= 0.5).astype(int) * 4 + np.digitize(np.abs(offset), [0.5, 1.2, 2.4])
    rng = np.random.default_rng(615)
    for b in np.unique(bins):
        sel = np.flatnonzero(bins == b)
        row[sel] = rng.permutation(sel)
    terms = [fit(np.c_[base, v], offset, y, weights) for v in (resid, resid[row])]
    old = target + qb @ define
    new = np.stack([target + np.c_[qb, rq] @ v for v in terms])
    return new - old, dict(
        base=define.tolist(),
        expanded=[t.tolist() for t in terms],
        scale=scale.tolist(),
        projection=proj.tolist(),
    )


def main():
    ids, y, best, known, later = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    groups = ids.astype("U4")
    bank = []
    results = np.full((2, len(y)), np.nan)
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={}, coefficients={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        assert not np.intersect1d(groups[t], groups[q]).size
        x = evidence(f"fold{k}", ids, y, t, q)
        for train, ask in GroupKFold(3, shuffle=True, random_state=615).split(q, groups=groups[q]):
            assert not np.intersect1d(groups[q[train]], groups[q[ask]]).size
            delta, _ = readout(best[q[train]], x[train], y[q[train]], best[q[ask]], x[ask])
            results[:, q[ask]] = expit(odds(best[q[ask]]) + 0.5 * delta)
        report["folds"][str(k)] = comparison(y[q], best[q], results[0, q])
        bank.append((q, x))
    assert np.array_equal(np.isfinite(results), np.broadcast_to(known, results.shape))
    scopes = {"overall": known, "later": later}
    scopes.update({key: known & g[: len(y)] for key, g in groups_for_report(ids).items()})
    for name, mask in scopes.items():
        report[name] = [comparison(y[mask], best[: len(y)][mask], s[mask]) for s in results]
    primary, control = report["overall"]
    report["full_fit"] = (
        primary["net"] > max(control["net"], 0)
        and primary["after_log_loss"] < primary["before_log_loss"]
        and report["later"][0]["net"] >= 0
    )
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(
        OUT / "held.npz", ids=ids[: len(y)][known], q=np.flatnonzero(known), scores=results[:, known]
    )
    if report["full_fit"]:
        qtest = np.arange(len(y), len(ids))
        feat = evidence("full", ids, y, np.arange(len(y)), qtest)
        increments = []
        for k, (q, x) in enumerate(bank):
            assert not np.intersect1d(groups[q], groups[qtest]).size
            delta, report["coefficients"][str(k)] = readout(best[q], x, y[q], best[qtest], feat)
            increments.append(delta[0])
        initial = np.full(len(qtest), 0.5)
        head = expit(np.mean(increments, axis=0))
        final = replay(best[qtest], initial, head, 0.5, 1e-7)
        report["test_changes"] = int(((final >= 0.5) != (best[qtest] >= 0.5)).sum())
        freeze(
            ids[qtest],
            best[qtest],
            initial,
            head,
            final,
            report,
            version="rank_first_incumbent_evidence_calibration",
            weight=0.5,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(primary["net"], control["net"], report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
