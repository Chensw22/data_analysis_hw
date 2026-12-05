"""Check whether two distinct estimators agree on registration/receipt interaction evidence."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_pair_density_d05.evaluate import OUT, REPORT, joint_probabilities
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity


def forecast(tag, ids, y, t, q, second=False):
    raw = joint_probabilities(tag, ids, y, t, q, second)
    with np.load(OUT / f"{tag}_factors.npz") as z:
        for key, val in (("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t])):
            np.testing.assert_array_equal(z[key], val)
        sleep = z["sleep"]
        reg, fees, joint = z["views"]

    return interaction(raw, sleep, reg, fees, joint)


def interaction(raw, prior, reg, fees, joint):
    real = raw[:, :, 1, 1] / raw[:, :, :, 1].sum(2)
    fake = raw[:, :, 1, 0] / raw[:, :, :, 0].sum(2)

    def odds(v):
        return logit(v.clip(1e-7, 1 - 1e-7))

    together = odds(reg) + odds(fees) - odds(prior)
    direct = odds(joint) - together
    density = odds(real) - odds(fake)
    np.testing.assert_allclose(
        density,
        np.log(raw[:, :, 1, 1] / raw[:, :, 1, 0]) - np.log(raw[:, :, 0, 1] / raw[:, :, 0, 0]),
        atol=1e-8,
    )
    correction = np.where(direct * density > 0, np.sign(direct) * np.minimum(abs(direct), abs(density)), 0)
    return (
        expit(together),
        expit(together + correction),
        expit(together + density),
        joint,
        direct * density > 0,
    )


def main():
    ids, y, best, known, later = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    old = np.full(len(y), np.nan)
    tree = old.copy()
    native, density, scores = (np.full((2, len(y)), np.nan) for _ in range(3))
    agree = np.zeros((2, len(y)), bool)
    report = dict(reference=59376537, protocol=sha256(REPORT / "factorization_protocol.json"), folds={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        a, b, d, j, consensus = forecast(f"fold{k}", ids, y, t, q)
        old[q], native[:, q], density[:, q], tree[q], agree[:, q] = a, b, d, j, consensus
        scores[:, q] = replay(best[q], a, b, 0.25, 1e-7)
        report["folds"][str(k)] = comparison(y[q], best[q], scores[0, q])
    assert np.array_equal(np.isfinite(scores), np.tile(known, (2, 1)))
    for name, mask in (("overall", known), ("later", later)):
        report[name] = {
            a: dict(
                agreement=int(agree[i, mask].sum()),
                native=comparison(y[mask], old[mask], native[i, mask]),
                inferred_joint=comparison(y[mask], old[mask], density[i, mask]),
                fitted_joint=comparison(y[mask], old[mask], tree[mask]),
                transfer=comparison(y[mask], best[: len(y)][mask], scores[i, mask]),
            )
            for i, a in enumerate(("real", "permuted"))
        }
    total = report["overall"]["real"]["transfer"]["net"]
    report["full_fit"] = (
        total > 0
        and total > report["overall"]["permuted"]["transfer"]["net"]
        and report["later"]["real"]["transfer"]["net"] >= 0
    )
    if report["full_fit"] and all((OUT / f).exists() for f in ("full.npz", "full_factors.npz")):
        q = np.arange(len(y), len(ids))
        a, b, *_ = forecast("full", ids, y, np.arange(len(y)), q)
        pred = replay(best[q], a, b[0], 0.25, 1e-7)
        report["test_changes"] = int(((pred >= 0.5) != (best[q] >= 0.5)).sum())
        freeze(ids[q], best[q], a, b[0], pred, report, version="rank_first_receipt_interaction", weight=0.25)
    (REPORT / "interaction.json").write_text(json.dumps(report, indent=2) + "\n")
    print(total, report["overall"]["permuted"]["transfer"]["net"], report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
