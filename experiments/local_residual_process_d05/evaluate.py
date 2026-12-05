"""Audit kernel posterior predictions and transfer them to the scored model."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.local_residual_process_d05.run import OUT, REPORT, PARAMETERS, inputs
from experiments.receipt_heterogeneity_d05.evaluate import odds
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256


def read(tag, ids, y, t, q):
    t0, q0, _, donor, cal, fit, _, eta, source = inputs(tag, ids, y)
    np.testing.assert_array_equal(t0, t)
    np.testing.assert_array_equal(q0, q)
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("donor", ids[donor]),
            ("calibration", ids[cal]),
            ("readout", ids[fit]),
            ("source", source),
            ("base", expit(eta[q])),
        ):
            np.testing.assert_array_equal(z[k], v)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        base = z["base"]
        p = z["p"]
        comp = z["components"]
        var = z["variance"]
        coefs = z["coef"]
    assert ((coefs >= 0) & (coefs <= 1)).all() and np.all(coefs.sum(axis=-1) <= 1 + 1e-8)
    np.testing.assert_allclose(p, base + np.einsum("abr,rbq->abq", coefs, comp - base), atol=1e-11)
    for j, (sd, _) in enumerate(PARAMETERS):
        assert np.all((var[j] >= 0) & (var[j] <= sd**2 + 1e-8))
    return base, np.concatenate([expit(odds(p).mean(0))[None], p, comp]), coefs, var


def main():
    ids, y, parent, known, late = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    base = np.full(len(y), np.nan)
    held = np.full((6, 2, len(y)), np.nan)
    native = held.copy()
    variance = []
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={}, mixture_weights={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        a, b, w, v = read(f"fold{k}", ids, y, t, q)
        base[q] = a
        native[:, :, q] = b
        held[:, :, q] = replay(parent[q], a, b, 0.25, 1e-7)
        report["folds"][k] = comparison(y[q], parent[q], held[0, 0, q])
        report["mixture_weights"][k] = w.tolist()
        variance.append(v)
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    _, g, n = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    solo = n[g[: len(y)]] == 1
    for label, m in (("overall", known), ("later", late), ("solo", known & solo), ("party", known & ~solo)):
        report[label] = {
            method: {
                arm: dict(
                    transfer=comparison(y[m], parent[: len(y)][m], held[i, j, m]),
                    native=comparison(y[m], base[m], native[i, j, m]),
                )
                for j, arm in enumerate(("real", "reflected"))
            }
            for i, method in enumerate(
                ("combined", "cal_a", "cal_b", "small_short", "large_short", "large_long")
            )
        }
    report["mean_posterior_variance"] = np.concatenate(variance, axis=2).mean(2).tolist()
    gain, null = [v["transfer"]["net"] for v in report["overall"]["combined"].values()]
    quality = report["overall"]["combined"]["real"]["native"]
    later = report["later"]["combined"]["real"]["transfer"]["net"]
    report["eligible"] = bool(
        gain > max(0, null)
        and later >= 0
        and (quality["net"] > 0 or quality["after_log_loss"] < quality["before_log_loss"])
    )
    if report["eligible"] and (OUT / "full.npz").exists():
        q = np.arange(len(y), len(ids))
        a, b, *_ = read("full", ids, y, np.arange(len(y)), q)
        new = replay(parent[q], a, b[0, 0], 0.25, 1e-7)
        report["changed"] = int(((new >= 0.5) != (parent[q] >= 0.5)).sum())
        freeze(
            ids[q],
            parent[q],
            a,
            b[0, 0],
            new,
            report,
            version="rank_first_local_residual_process",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(gain, null, quality["net"], later, report["eligible"])


if __name__ == "__main__":
    main()
