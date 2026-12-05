"""Audit and transfer predictions based on all independent namesake bookings."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.crossfit_name_effect_d05.run import OUT, REPORT, names, scores
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256


def read(tag, ids, y, t, q, data):
    g, _, key, *_ = data
    expected = np.flatnonzero(key[t, 0] >= 0)
    _, source = scores(tag, ids, t, q)
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (("t", t), ("q", q), ("labels", y[t]), ("ids", ids[q]), ("source", source)):
            np.testing.assert_array_equal(z[k], v)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        for j in (0, 1):
            banks = [z[f"bank{j}_{i}"] for i in (0, 1)]
            np.testing.assert_array_equal(np.sort(np.r_[*banks]), expected)
            assert not np.intersect1d(g[t[banks[0]]], g[t[banks[1]]]).size
            for i, b in enumerate(banks):
                np.testing.assert_array_equal(np.sort(z[f"shuffle{j}_{i}"]), np.arange(len(b)))
        p = z["p"]
        count = z["coverage"]
    freq = np.bincount(key[t[expected], 0], minlength=key[:, 0].max() + 1)
    np.testing.assert_array_equal(count, np.where(key[q, 0] >= 0, freq[key[q, 0].clip(0)], 0))
    baseline = p[:, :, :, 0]
    new = p[:, :, :, 1]
    np.testing.assert_array_equal(baseline[..., count == 0], new[..., count == 0])
    delta = odds(new) - odds(baseline)
    replica = shared_delta(delta[:, :, 0], delta[:, :, 1])
    priors = shared_delta(*delta).swapaxes(0, 1)
    base = odds(baseline).mean(axis=(0, 2))
    moves = np.stack([shared_delta(*replica), *replica, *priors])
    return expit(base), expit(base + moves), count, p


def main():
    ids, y, parent, known, later = load_booking_conformity()
    data = names(ids)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    old = np.full((2, len(y)), np.nan)
    held = np.full((5, 2, len(y)), np.nan)
    native = held.copy()
    count = np.zeros(len(y), int)
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        a, b, n, _ = read(f"fold{k}", ids, y, t, q, data)
        old[:, q], native[:, :, q], count[q] = a, b, n
        held[:, :, q] = replay(parent[q], a, b, 0.25, 1e-7)
        report["folds"][k] = comparison(y[q], parent[q], held[0, 0, q])
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    for name, m in (
        ("overall", known),
        ("later", later),
        ("namesake", count > 0),
        ("three_donors", count >= 3),
    ):
        report[name] = {
            method: {
                arm: dict(
                    transfer=comparison(y[m], parent[: len(y)][m], held[i, j, m]),
                    native=comparison(y[m], old[j, m], native[i, j, m]),
                )
                for j, arm in enumerate(("real", "shuffled"))
            }
            for i, method in enumerate(("shared", "split_a", "split_b", "binary", "continuous"))
        }
    real, null = [v["transfer"]["net"] for v in report["overall"]["shared"].values()]
    quality = report["namesake"]["shared"]["real"]["native"]
    late = report["later"]["shared"]["real"]["transfer"]["net"]
    report["full_fit"] = bool(
        real > max(0, null)
        and late >= 0
        and (quality["net"] > 0 or quality["after_log_loss"] < quality["before_log_loss"])
    )
    if report["full_fit"] and (OUT / "full.npz").exists():
        q = np.arange(len(y), len(ids))
        a, b, *_ = read("full", ids, y, np.arange(len(y)), q, data)
        pred = replay(parent[q], a[0], b[0, 0], 0.25, 1e-7)
        report["changed"] = int(((pred >= 0.5) != (parent[q] >= 0.5)).sum())
        freeze(
            ids[q],
            parent[q],
            a[0],
            b[0, 0],
            pred,
            report,
            version="rank_first_crossfit_name_effect",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(real, null, late, quality["net"], quality["rows"], report["full_fit"])


if __name__ == "__main__":
    main()
