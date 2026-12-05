"""Calibrate within-outcome difficulty odds using bookings held out of all context models."""

from pathlib import Path
import json
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "subclass_evidence_d05"
REPORT = ROOT / "reports" / OUT.name


def fit_predict(matrix, offset, truth):
    n = len(truth)
    penalty = np.full(matrix.shape[1], 16.0)
    penalty[0] = 1.0

    def objective(coef):
        eta = offset[:n] + matrix[:n] @ coef
        return (np.logaddexp(0, eta) - truth * eta).sum() + 0.5 * penalty @ coef**2, matrix[:n].T @ (
            expit(eta) - truth
        ) + penalty * coef

    model = minimize(objective, np.zeros(matrix.shape[1]), jac=True, method="L-BFGS-B")
    assert model.success, model.message
    return expit(offset[n:] + matrix[n:] @ model.x), model.x


def calibration_packet(tag, ids, y, q, second=False):
    source = OUT / f"{tag}.npz"
    path = OUT / f"{tag}_second.npz" if second else source
    with np.load(path) as z:
        s, cal = z["s"], z["cal"]
        for key, v in (("context", ids[s]), ("labels", y[s]), ("q", q), ("ask", ids[np.r_[cal, q]])):
            np.testing.assert_array_equal(z[key], v)
        group = np.array([v[:4] for v in ids])
        assert len(np.unique(group[cal])) == len(cal)
        assert not np.intersect1d(group[cal], group[np.r_[s, q]]).size
        if second:
            assert z["source"].item() == sha256(source)
        return s, cal, z["binary"], z["teacher"], z["joint"]


def forecast(tag, ids, y, q, calibration="first", *, compatible=False):
    if calibration not in ("first", "second", "pooled"):
        raise ValueError(calibration)
    s, cal, binary, teacher, joint = calibration_packet(tag, ids, y, q, second=calibration == "second")
    if calibration == "pooled":
        s2, cal2, binary2, teacher2, joint2 = calibration_packet(tag, ids, y, q, second=True)
        np.testing.assert_array_equal(s, s2)
        group = np.array([v[:4] for v in ids])
        assert not np.intersect1d(group[cal], group[cal2]).size
        n1, n2 = len(cal), len(cal2)
        for left, right in (
            (binary, binary2),
            (teacher, teacher2),
            (joint.transpose(1, 0, 2), joint2.transpose(1, 0, 2)),
        ):
            np.testing.assert_array_equal(left[n1:], right[n2:])
        binary = np.r_[binary[:n1], binary2[:n2], binary[n1:]]
        teacher = np.r_[teacher[:n1], teacher2[:n2], teacher[n1:]]
        joint = np.concatenate([joint[:, :n1], joint2[:, :n2], joint[:, n1:]], axis=1)
        cal = np.r_[cal, cal2]
    d = logit(binary.clip(1e-7, 1 - 1e-7))
    h = logit(teacher.clip(1e-7, 1 - 1e-7))
    if compatible:
        with np.load(OUT / f"{tag}.npz") as z:
            outcomes = y[s].astype(int)
            margins = (2 * outcomes - 1) * logit(z["support_teacher"].clip(1e-7, 1 - 1e-7))
            cuts = np.array([np.median(margins[outcomes == c]) for c in (0, 1)])
            np.testing.assert_array_equal(2 * outcomes + (margins < cuts[outcomes]), z["encodings"][0])
        flags = np.column_stack([-h, h]) < cuts
    n = len(cal)
    base, expanded, notes = [], [], []
    for arm, raw in enumerate(joint):
        mass = raw.reshape(-1, 2, 2).clip(1e-8, 1)
        total = logit(mass[:, 1, :].sum(1).clip(1e-7, 1 - 1e-7))
        ratios = np.log(mass[:, :, 1] / mass[:, :, 0])
        x = np.column_stack([d, h - d, total - d])
        if compatible:
            conditional = mass / mass.sum(2, keepdims=True)
            ratios = np.log(np.take_along_axis(conditional, flags.astype(int)[:, :, None], axis=2)[:, :, 0])
            x = np.column_stack([x, flags])
        x = (x - x[:n].mean(0)) / x[:n].std(0).clip(0.02)
        x = np.c_[np.ones(len(x)), x]
        projection = np.linalg.lstsq(x[:n], ratios[:n], rcond=None)[0]
        extra = ratios - x @ projection
        np.testing.assert_allclose(x[:n].T @ extra[:n], 0, atol=1e-7)
        scale = extra[:n].std(0).clip(0.02)
        extra /= scale
        prior, base_coef = fit_predict(x, d, y[cal])
        revised, full_coef = fit_predict(np.c_[x, extra], d, y[cal])
        base.append(prior)
        expanded.append(revised)
        notes.append(
            dict(
                base_coef=base_coef.tolist(),
                expanded_coef=full_coef.tolist(),
                projection=projection.tolist(),
                scale=scale.tolist(),
            )
        )
        if arm == 0:
            rng = np.random.default_rng(441)
            shuffled = extra.copy()
            bins = (h[:n] >= 0).astype(int) * 4 + np.digitize(np.abs(h[:n]), [0.5, 1.2, 2.4])
            if compatible:
                bins = 4 * bins + 2 * flags[:n, 0] + flags[:n, 1]
            for group_id in np.unique(bins):
                ix = np.flatnonzero(bins == group_id)
                shuffled[ix] = extra[rng.permutation(ix)]
            placebo, coef = fit_predict(np.c_[x, shuffled], d, y[cal])
            notes[-1]["shuffled_coef"] = coef.tolist()
    return np.stack([base[0], base[1], base[0]]), np.stack([expanded[0], expanded[1], placebo]), notes


def main():
    ids, y, best, known, later = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        fold = z["folds"][0, : len(y)]
    base = np.full((3, len(y)), np.nan)
    heads = base.copy()
    scores = base.copy()
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={}, coefficients={})
    for k in (4, 0, 1, 2, 3):
        q = np.flatnonzero(known & (fold == k))
        a, b, notes = forecast(f"fold{k}", ids, y, q)
        base[:, q], heads[:, q] = a, b
        scores[:, q] = replay(best[q], a, b, 0.5, 1e-7)
        report["folds"][str(k)] = comparison(y[q], best[q], scores[0, q])
        report["coefficients"][str(k)] = notes
    np.testing.assert_array_equal(np.isfinite(scores), np.tile(known, (3, 1)))
    report["arms"] = {}
    for i, name in enumerate(("true", "random_labels", "shuffled_features")):
        report["arms"][name] = dict(
            native=comparison(y[known], base[i, known], heads[i, known]),
            transfer=comparison(y[known], best[: len(y)][known], scores[i, known]),
            late=comparison(y[later], best[: len(y)][later], scores[i, later]),
        )
    nets = [p["transfer"]["net"] for p in report["arms"].values()]
    report["full_fit"] = nets[0] > 0 and nets[0] >= max(nets[1:]) and report["folds"]["4"]["net"] >= -1
    if report["full_fit"] and (OUT / "full.npz").is_file():
        q = np.arange(len(y), len(ids))
        a, b, notes = forecast("full", ids, y, q)
        final = replay(best[q], a[0], b[0], 0.5, 1e-7)
        report["test_changes"] = int(((final >= 0.5) != (best[q] >= 0.5)).sum())
        report["coefficients"]["full"] = notes
        freeze(
            ids[q],
            best[q],
            a[0],
            b[0],
            final,
            report,
            version="rank_first_conditional_difficulty_odds",
            weight=0.5,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(nets, report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
