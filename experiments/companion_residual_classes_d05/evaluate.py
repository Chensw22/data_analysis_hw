"""Decode transport outcomes without observing the auxiliary companion residual."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "companion_residual_classes_d05"
REPORT = ROOT / "reports" / OUT.name


def read(tag, ids, y, t, q):
    with np.load(OUT / f"{tag}.npz") as z:
        s = z["s"]
        _, inverse, counts = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
        for key, val in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("context", ids[s]),
            ("baseline", 2 * y[s].astype(int) + (counts[inverse[s]] > 1)),
            ("size", counts[inverse[q]]),
        ):
            np.testing.assert_array_equal(z[key], val)
        assert np.isin(s, t).all()
        np.testing.assert_array_equal(z["classes"] // 3, np.tile(y[s], (2, 1)))
        assert z["source"].item() == sha256(ART / "tabicl_support_prevalence_d04" / f"{tag}_teacher.npz")
        group = z["size"] > 1
        orig = z["original"].reshape(len(q), 2, 2)
        raw = z["joint"].reshape(2, len(q), 2, 3)
        baseline = orig[np.arange(len(q)), :, group.astype(int)]
        selected = np.where(group[None, :, None], raw[:, :, :, 1:].sum(3), raw[:, :, :, 0])
        before = baseline[:, 1] / baseline.sum(1)
        after = selected[:, :, 1] / selected.sum(2)
    return np.stack([before, orig[:, 1].sum(1)]), np.stack([after, raw[:, :, 1, :].sum(2)]), group


def main():
    ids, y, parent, known, late = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    base = np.full((2, len(y)), np.nan)
    new, preds = (np.full((2, 2, len(y)), np.nan) for _ in range(2))
    groups = np.zeros(len(y), bool)
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        a, b, g = read(f"fold{k}", ids, y, t, q)
        base[:, q], new[:, :, q], groups[q] = a, b, g
        preds[:, :, q] = replay(parent[q], a[:, None, :], b, 0.25, 1e-7)
        report["folds"][str(k)] = comparison(y[q], parent[q], preds[0, 0, q])
    np.testing.assert_array_equal(np.isfinite(preds), np.broadcast_to(known, preds.shape))
    for phase, m in (
        ("overall", known),
        ("later", late),
        ("group", known & groups),
        ("solo", known & ~groups),
    ):
        report[phase] = {
            key: {
                arm: dict(
                    native=comparison(y[m], base[i, m], new[i, j, m]),
                    transfer=comparison(y[m], parent[: len(y)][m], preds[i, j, m]),
                )
                for j, arm in enumerate(("real", "permuted"))
            }
            for i, key in enumerate(("conditioned", "marginal"))
        }
    nets = [v["transfer"]["net"] for v in report["overall"]["conditioned"].values()]
    report["full_fit"] = (
        nets[0] > max(0, nets[1]) and report["later"]["conditioned"]["real"]["transfer"]["net"] >= 0
    )
    if report["full_fit"] and (OUT / "full.npz").exists():
        q = np.arange(len(y), len(ids))
        a, b, _ = read("full", ids, y, np.arange(len(y)), q)
        pred = replay(parent[q], a[0], b[0, 0], 0.25, 1e-7)
        report["test_changes"] = int(((pred >= 0.5) != (parent[q] >= 0.5)).sum())
        freeze(
            ids[q],
            parent[q],
            a[0],
            b[0, 0],
            pred,
            report,
            version="rank_first_companion_residual_classes",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(nets, report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
