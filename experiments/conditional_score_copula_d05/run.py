"""Compare outcome-specific and shared copulas of the calibrated base and difficulty scores."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit, ndtri
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_heterogeneity_d05.evaluate import odds
from experiments.subclass_evidence_d05.readout import calibration_packet, forecast as readout
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

REPORT = ROOT / "reports/conditional_score_copula_d05"


def coordinate_data(tag, ids, y, q, arm, mode):
    datasets = []
    for second in (False, True) if mode == "pooled" else (mode == "second",):
        _, cal, d, h, joint = calibration_packet(tag, ids, y, q, second)
        mass = joint[arm].reshape(-1, 2, 2).clip(1e-8, 1)
        x = np.column_stack([d, h, np.log(mass[:, :, 1] / mass[:, :, 0])])
        datasets.append((cal, x[: len(cal)], x[len(cal) :]))
    if len(datasets) == 2:
        a, b = datasets
        assert not np.intersect1d(ids[a[0]].astype("U4"), ids[b[0]].astype("U4")).size
        np.testing.assert_array_equal(a[2], b[2])
    return y[np.concatenate([a[0] for a in datasets])], np.vstack([a[1] for a in datasets]), datasets[0][2]


def normal_scores(reference, values):
    out = np.empty_like(values)
    for col, train in enumerate(reference.T):
        ordered = np.sort(train)
        v = values[:, col]
        ranks = 0.5 * (np.searchsorted(ordered, v, side="left") + np.searchsorted(ordered, v, side="right"))
        out[:, col] = ndtri((ranks + 0.5) / (len(ordered) + 1))
    return out


def corr(z):
    return 0.95 * np.corrcoef(z.T) + 0.05 * np.eye(z.shape[1])


def log_copula(z, cor):
    sign, det = np.linalg.slogdet(cor)
    assert sign > 0
    return -0.5 * (det + np.einsum("ij,ij->i", z, z @ (np.linalg.inv(cor) - np.eye(len(cor)))))


def correction(tag, ids, y, q, mode, arm):
    labels, raw, query = coordinate_data(tag, ids, y, q, arm, mode)
    training = np.empty_like(raw)
    forecasts = []
    for c in (0, 1):
        has = labels == c
        training[has] = normal_scores(raw[has], raw[has])
        forecasts.append(normal_scores(raw[has], query))
    placebo = np.random.default_rng(531).permutation(labels)
    values = []
    for assignment in (labels, placebo):
        cs = np.stack([corr(training[assignment == c]) for c in (0, 1)])
        common = np.average(cs, axis=0, weights=np.bincount(assignment.astype(int)))
        likelihood = []
        for c, z in enumerate(forecasts):
            diff = log_copula(z, cs[c]) - log_copula(z, common)
            base = log_copula(z[:, :2], cs[c, :2, :2]) - log_copula(z[:, :2], common[:2, :2])
            likelihood.append(diff - base)
        values.append(np.clip(likelihood[1] - likelihood[0], -2, 2))
    return np.stack(values)


def forecast(tag, ids, y, q, mode):
    _, p, _ = readout(tag, ids, y, q, mode)
    true, null = correction(tag, ids, y, q, mode, 0)
    random, _ = correction(tag, ids, y, q, mode, 1)
    base = p[[0, 0, 1]]
    return base, expit(odds(base) + np.stack([true, null, random]))


def main():
    ids, y, best, known, later = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        fold = z["folds"][0, : len(y)]
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), modes={})
    for mode in ("first", "second", "pooled"):
        old, new, scores = (np.full((3, len(y)), np.nan) for _ in range(3))
        result = dict(folds={})
        for k in range(5):
            q = np.flatnonzero(known & (fold == k))
            a, b = forecast(f"fold{k}", ids, y, q, mode)
            old[:, q], new[:, q] = a, b
            scores[:, q] = replay(best[q], a, b, 0.25, 1e-7)
            result["folds"][str(k)] = comparison(y[q], best[q], scores[0, q])
        assert np.array_equal(np.isfinite(scores), np.tile(known, (3, 1)))
        for phase, mask in (("overall", known), ("later", later)):
            result[phase] = {
                arm: dict(
                    native=comparison(y[mask], old[i, mask], new[i, mask]),
                    transfer=comparison(y[mask], best[: len(y)][mask], scores[i, mask]),
                )
                for i, arm in enumerate(("true", "shuffled_correlations", "shuffled_encoding"))
            }
        report["modes"][mode] = result
    modes = report["modes"]
    net = [v["transfer"]["net"] for v in modes["pooled"]["overall"].values()]
    report["full_fit"] = (
        net[0] > max(0, *net[1:])
        and modes["pooled"]["later"]["true"]["transfer"]["net"] >= 0
        and all(modes[m]["overall"]["true"]["transfer"]["net"] >= 0 for m in ("first", "second"))
    )
    if report["full_fit"]:
        q = np.arange(len(y), len(ids))
        a, b = forecast("full", ids, y, q, "pooled")
        pred = replay(best[q], a[0], b[0], 0.25, 1e-7)
        report["test_changes"] = int(((pred >= 0.5) != (best[q] >= 0.5)).sum())
        freeze(
            ids[q],
            best[q],
            a[0],
            b[0],
            pred,
            report,
            version="rank_first_conditional_score_copula",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(net, report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
