"""Require agreement of two booking-disjoint calibration fits near the incumbent threshold."""

import hashlib
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.discrete_receipt_diffusion_d05.evaluate import forecast as discrete
from experiments.incumbent_evidence_calibration_d05.run import readout
from experiments.receipt_heterogeneity_d05.evaluate import (
    forecast as patterns,
    odds,
    shared_delta,
    groups_for_report,
)
from experiments.tabicl_receipt_auth_d05.binary import forecast as augmented
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

REPORT = ROOT / "reports/booking_margin_replication_d05"
OUT = ART / REPORT.name


def features(tag, ids, y, t, q):
    vec = []
    for fn in (augmented, patterns, discrete):
        a, b = fn(tag, ids, y, t, q)
        vec.append(odds(b[0, 0]) - odds(a))
    with np.load(ART / "joint_receipt_diffusion_d05" / f"{tag}.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids[q])
        vec.append((z["density"][0, 1] - z["density"][0, 0]).clip(-3, 3))
    return np.stack(vec, axis=1)


def taper(p):
    return np.exp(-0.5 * (odds(p) / 1.25) ** 2)


def calibrated(p, x, y, pq, xq):
    w = taper(p)
    return readout(p, x, y, pq, xq, weights=w / w.mean())


def main():
    ids, y, parent, known, later = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    groups = ids.astype("U4")
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={}, coefficients={})
    scores = np.full((2, len(y)), np.nan)
    banks = []
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        assert not np.intersect1d(groups[t], groups[q]).size
        x = features(f"fold{k}", ids, y, t, q)
        parts = [ask for _, ask in GroupKFold(3, shuffle=True, random_state=927).split(q, groups=groups[q])]
        assert all(
            not np.intersect1d(groups[q[a]], groups[q[b]]).size for a, b in itertools.combinations(parts, 2)
        )
        banks.append((q, x, parts))
        report["coefficients"][str(k)] = {}
        for i, ask in enumerate(parts):
            other = [v for j, v in enumerate(parts) if j != i]
            predictions = [calibrated(parent[q[v]], x[v], y[q[v]], parent[q[ask]], x[ask]) for v in other]
            left, right = [p for p, _ in predictions]
            delta = taper(parent[q[ask]]) * shared_delta(left, right)
            scores[:, q[ask]] = expit(odds(parent[q[ask]]) + 0.5 * delta)
            report["coefficients"][str(k)][str(i)] = [
                dict(
                    training_ids_sha256=hashlib.sha256("\n".join(ids[q[v]]).encode()).hexdigest(),
                    **fit,
                )
                for v, (_, fit) in zip(other, predictions)
            ]
        report["folds"][str(k)] = comparison(y[q], parent[q], scores[0, q])
    assert np.array_equal(np.isfinite(scores), np.broadcast_to(known, scores.shape))
    for phase, mask in {
        "overall": known,
        "later": later,
        **{key: v[: len(y)] & known for key, v in groups_for_report(ids).items()},
    }.items():
        report[phase] = [comparison(y[mask], parent[: len(y)][mask], row[mask]) for row in scores]
    primary, null = report["overall"]
    report["full_fit"] = (
        primary["net"] > max(0, null["net"])
        and primary["after_log_loss"] <= primary["before_log_loss"]
        and report["later"][0]["net"] >= 0
    )
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(
        OUT / "held.npz", q=np.flatnonzero(known), ids=ids[: len(y)][known], scores=scores[:, known]
    )
    if report["full_fit"] and (ART / "tabicl_receipt_auth_d05/full_binary.npz").is_file():
        ask = np.arange(len(y), len(ids))
        test = features("full", ids, y, np.arange(len(y)), ask)
        increments = []
        for q, x, parts in banks:
            forecasts = [calibrated(parent[q[v]], x[v], y[q[v]], parent[ask], test)[0][0] for v in parts]
            increments.extend(shared_delta(a, b) for a, b in itertools.combinations(forecasts, 2))
        assert len(increments) == 15
        delta = taper(parent[ask]) * np.mean(increments, axis=0)
        old = np.full(len(ask), 0.5)
        head = expit(delta)
        final = replay(parent[ask], old, head, 0.5, 1e-7)
        report["test_changes"] = int(((final >= 0.5) != (parent[ask] >= 0.5)).sum())
        freeze(
            ids[ask],
            parent[ask],
            old,
            head,
            final,
            report,
            version="rank_first_booking_margin_replication",
            weight=0.5,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(primary["net"], null["net"], report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
