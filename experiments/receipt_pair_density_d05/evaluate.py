"""Compare observed-receipt evidence with an identical table with permuted authenticity."""

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "receipt_pair_density_d05"
REPORT = ROOT / "reports" / OUT.name


def joint_probabilities(tag, ids, y, t, q, second=False):
    path = OUT / (f"{tag}_second.npz" if second else f"{tag}.npz")
    with np.load(path) as z:
        for key, v in (("t", t), ("labels", y[t]), ("q", q), ("ids", ids[q])):
            np.testing.assert_array_equal(z[key], v)
        np.testing.assert_array_equal(np.sort(z["donors"]), np.sort(ids[t]))
        assert np.all(np.array([s[:4] for s in z["donors"]]) != np.array([s[:4] for s in ids[t]]))
        raw = z["prob"].reshape(2, len(q), 2, 2)
    np.testing.assert_allclose(raw.sum(axis=(2, 3)), 1)
    return raw


def read(tag, ids, y, t, q, second=False):
    raw = joint_probabilities(tag, ids, y, t, q, second)
    return raw[:, :, 1].sum(2), raw[:, :, 1, 1] / raw[:, :, :, 1].sum(2)


def main():
    ids, y, best, known, later = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    old, new, scores = (np.full((2, len(y)), np.nan) for _ in range(3))
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={})
    for k in range(5):
        q = np.flatnonzero(known & (f == k))
        t = np.flatnonzero(~r & (f != k))
        a, b = read(f"fold{k}", ids, y, t, q)
        old[:, q], new[:, q] = a, b
        scores[:, q] = replay(best[q], a, b, 0.25, 1e-7)
        report["folds"][str(k)] = comparison(y[q], best[q], scores[0, q])
    assert np.array_equal(np.isfinite(scores), np.tile(known, (2, 1)))
    for name, mask in (("overall", known), ("later", later)):
        report[name] = {
            key: dict(
                native=comparison(y[mask], old[i, mask], new[i, mask]),
                transfer=comparison(y[mask], best[: len(y)][mask], scores[i, mask]),
            )
            for i, key in enumerate(("real", "permuted"))
        }
    total = report["overall"]["real"]["transfer"]["net"]
    report["full_fit"] = (
        total > 0
        and total > report["overall"]["permuted"]["transfer"]["net"]
        and report["later"]["real"]["transfer"]["net"] >= 0
    )
    if report["full_fit"] and (OUT / "full.npz").exists():
        q = np.arange(len(y), len(ids))
        a, b = read("full", ids, y, np.arange(len(y)), q)
        pred = replay(best[q], a[0], b[0], 0.25, 1e-7)
        report["test_changes"] = int(((pred >= 0.5) != (best[q] >= 0.5)).sum())
        freeze(
            ids[q], best[q], a[0], b[0], pred, report, version="rank_first_receipt_authenticity", weight=0.25
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(total, report["overall"]["permuted"]["transfer"]["net"], report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
