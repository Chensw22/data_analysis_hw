"""Validate cross-booking residual predictions from two independent name panels."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.name_residual_copula_d05.run import OUT, REPORT, covariance, names
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256


def read(tag, ids, y, t, q):
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t])):
            np.testing.assert_array_equal(z[k], v)
        assert z["source"].item() == sha256(
            ART / "view_disagreement_codes_d05" / f"{tag}_teachers.npz"
        ) and z["protocol"].item() == sha256(REPORT / "protocol.json")
        a, b = z["bank0"], z["bank1"]
        g = ids.astype("U4")
        bank = np.r_[a, b]
        assert np.isin(bank, t).all() and len(np.unique(g[bank])) == len(bank)
        for i, rows in enumerate((a, b)):
            np.testing.assert_array_equal(z[f"bank_labels{i}"], y[rows])
            np.testing.assert_array_equal(np.sort(z[f"shuffle{i}"]), np.arange(len(rows)))
        p = z["p"]
        w = np.stack([z[f"weight{i}"] for i in (0, 1)])
        count = np.stack([z[f"counts{i}"] for i in (0, 1)])
    base = odds(p[:, :, 0]).mean(0)
    d = odds(p[:, :, 1]) - odds(p[:, :, 0])
    return expit(base), expit(base + np.concatenate([shared_delta(*d)[None], d])), count, w, p


def main():
    rho = np.linspace(0, 0.8, 12)
    np.testing.assert_allclose(
        covariance(np.zeros_like(rho), np.zeros_like(rho), rho), np.arcsin(rho) / (2 * np.pi), atol=1e-11
    )
    ids, y, parent, known, late = load_booking_conformity()
    _, _, key, *_ = names(ids)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    base = np.full((2, len(y)), np.nan)
    native, held = (np.full((3, 2, len(y)), np.nan) for _ in range(2))
    eligible = np.zeros(len(y), bool)
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={}, correlations={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        a, b, count, w, _ = read(f"fold{k}", ids, y, t, q)
        base[:, q] = a
        native[:, :, q] = b
        held[:, :, q] = replay(parent[q], a, b, 0.25, 1e-7)
        eligible[q] = (count > 0).all(0)
        report["folds"][str(k)] = comparison(y[q], parent[q], held[0, 0, q])
        report["correlations"][str(k)] = w.tolist()
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    for name, m in (
        ("overall", known),
        ("eligible", eligible),
        ("later", late),
        ("name_present", known & (key[: len(y), 0] >= 0)),
        ("name_missing", known & (key[: len(y), 0] < 0)),
    ):
        report[name] = {
            method: {
                arm: dict(
                    transfer=comparison(y[m], parent[: len(y)][m], held[i, j, m]),
                    native=comparison(y[m], base[j, m], native[i, j, m]),
                )
                for j, arm in enumerate(("real", "shuffled"))
            }
            for i, method in enumerate(("shared", "bank_a", "bank_b"))
        }
    gain, control = [v["transfer"]["net"] for v in report["overall"]["shared"].values()]
    quality = report["eligible"]["shared"]["real"]["native"]
    report["full_fit"] = bool(
        gain > max(0, control)
        and report["later"]["shared"]["real"]["transfer"]["net"] >= 0
        and (quality["net"] > 0 or quality["after_log_loss"] < quality["before_log_loss"])
    )
    if report["full_fit"] and (OUT / "full.npz").exists():
        q = np.arange(len(y), len(ids))
        a, b, *_ = read("full", ids, y, np.arange(len(y)), q)
        pred = replay(parent[q], a[0], b[0, 0], 0.25, 1e-7)
        report["changed"] = int(((pred >= 0.5) != (parent[q] >= 0.5)).sum())
        freeze(
            ids[q],
            parent[q],
            a[0],
            b[0, 0],
            pred,
            report,
            version="rank_first_name_residual_copula",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        gain,
        control,
        report["later"]["shared"]["real"]["transfer"]["net"],
        quality["net"],
        report["full_fit"],
    )


if __name__ == "__main__":
    main()
