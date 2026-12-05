"""Compare simultaneous reference-grid balancing with the archived row-only normalization."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.receipt_pair_density_d05.interaction import forecast as original
from experiments.receipt_pair_density_d05.scored import load as scored
from experiments.receipt_ratio_normalization_d05.evaluate import FAMILY, REPORT, read
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART


def forecast(tag, ids, y, t, q):
    base, prev, inferred, joint, _ = original(tag, ids, y, t, q)
    with np.load(ART / FAMILY / f"{tag}_both.npz") as z:
        assert z["source"].item() == sha256(ART / FAMILY / f"{tag}.npz")
        for key, val in (("ids", ids[q]), ("q", q)):
            np.testing.assert_array_equal(z[key], val)
        assert np.isin(z["registration_bank"], t).all()
        assert (y[z["registration_bank"]] == np.arange(2)[None, :, None]).all()
        shifts = z["shift"]
        checks = z["diagnostics"]
    normalized = odds(inferred) - odds(base) + shifts[:, 1] - shifts[:, 0]
    new = expit(odds(base) + shared_delta(odds(joint) - odds(base), normalized))
    _, rows, _ = read(tag, ids, y, t, q)
    return (
        prev,
        rows[2],
        new,
        dict(
            max_residual=float(checks[:, -1].max()),
            max_iterations=int(checks[:, -2].max()),
            adjustment_quantiles=np.quantile(shifts, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        ),
    )


def main():
    ids, y, parent, known, late = scored()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    old, new, scores, rows = (np.full((2, len(y)), np.nan) for _ in range(4))
    report = dict(
        reference=59382812, protocol=sha256(REPORT / "two_margin_protocol.json"), folds={}, diagnostics={}
    )
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        a, row, b, d = forecast(f"fold{k}", ids, y, t, q)
        old[:, q], new[:, q] = a, b
        scores[:, q] = replay(parent[q], a, b, 0.25, 1e-7)
        rows[:, q] = replay(parent[q], a, row, 0.25, 1e-7)
        report["folds"][str(k)] = comparison(y[q], parent[q], scores[0, q])
        report["diagnostics"][str(k)] = d
    np.testing.assert_array_equal(np.isfinite(scores), np.broadcast_to(known, scores.shape))
    for phase, m in (("overall", known), ("later", late)):
        report[phase] = {
            arm: dict(
                native=comparison(y[m], old[j, m], new[j, m]),
                transfer=comparison(y[m], parent[: len(y)][m], scores[j, m]),
                versus_row_only=comparison(y[m], rows[j, m], scores[j, m]),
            )
            for j, arm in enumerate(("real", "permuted"))
        }
    a, b = report["overall"].values()
    report["full_fit"] = (
        a["transfer"]["net"] > max(0, b["transfer"]["net"])
        and a["versus_row_only"]["net"] >= 0
        and report["later"]["real"]["transfer"]["net"] >= 0
    )
    if report["full_fit"] and (ART / FAMILY / "full_both.npz").is_file():
        q = np.arange(len(y), len(ids))
        a, _, b, _ = forecast("full", ids, y, np.arange(len(y)), q)
        pred = replay(parent[q], a[0], b[0], 0.25, 1e-7)
        report["test_changes"] = int(((pred >= 0.5) != (parent[q] >= 0.5)).sum())
        freeze(
            ids[q],
            parent[q],
            a[0],
            b[0],
            pred,
            report,
            version="rank_first_two_margin_receipt_ratio",
            weight=0.25,
        )
    (REPORT / "two_margins.json").write_text(json.dumps(report, indent=2) + "\n")
    print([v["transfer"]["net"] for v in report["overall"].values()], report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
