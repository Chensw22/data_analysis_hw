"""Compare two independently defined ways to split each binary training outcome."""

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.risk_subclasses_d05.run import OUT, REPORT, average, comparison, freeze, replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity


def read(tag, ids, y, q):
    original = []
    for arm in range(2):
        with np.load(OUT / f"{tag}_{arm}.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[q])
            original.append(z["joint"][:, 2:].sum(1))
    with np.load(OUT / f"{tag}_balanced.npz") as z:
        np.testing.assert_array_equal(z["q"], q)
        np.testing.assert_array_equal(z["ids"], ids[q])
        np.testing.assert_array_equal(z["train"], ids[z["s"]])
        np.testing.assert_array_equal(z["labels"] // 2, np.tile(y[z["s"]], (2, 1)))
        balanced = z["joint"][:, :, 2:].sum(2)
    with np.load(ART / "tabicl_four_view_d03" / f"{tag}_ordinary.npz") as z:
        np.testing.assert_array_equal(z["query"], q)
        direct = z["p"]
    return direct, balanced, average(balanced, np.stack(original))


def main():
    ids, y, best, known, later = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f = z["folds"][0, : len(y)]
    direct = np.full(len(y), np.nan)
    banks = np.full((2, 2, len(y)), np.nan)
    report = dict(reference=59376537, protocol=sha256(REPORT / "balanced_protocol.json"), folds={})
    for k in range(5):
        q = np.flatnonzero(known & (f == k))
        d, p, avg = read(f"fold{k}", ids, y, q)
        direct[q] = d
        banks[0, :, q] = p.T
        banks[1, :, q] = avg.T
        report["folds"][str(k)] = comparison(y[q], best[q], replay(best[q], d, avg[0], 0.25, 1e-7))
    np.testing.assert_array_equal(np.isfinite(banks), np.tile(known, (2, 2, 1)))
    held = best[: len(y)][known]
    d = direct[known]
    heads = {}
    for i, name in enumerate(("balanced", "average")):
        for j, arm in enumerate(("true", "random")):
            p = banks[i, j, known]
            heads[f"{name}_{arm}"] = dict(
                native=comparison(y[known], d, p),
                transfer=comparison(y[known], held, replay(held, d, p, 0.25, 1e-7)),
            )
    net = heads["average_true"]["transfer"]["net"]
    report.update(
        heads=heads,
        full_fit=net > 0
        and net >= heads["average_random"]["transfer"]["net"]
        and report["folds"]["4"]["net"] >= -1,
    )
    if report["full_fit"] and (OUT / "full_balanced.npz").is_file():
        q = np.arange(len(y), len(ids))
        if not (OUT / "full_1.npz").is_file():
            from experiments.risk_subclasses_d05.run import forecast

            forecast("full", ids, y, np.arange(len(y)), q)
        d, p, avg = read("full", ids, y, q)
        final = replay(best[q], d, avg[0], 0.25, 1e-7)
        report["test_changes"] = int(((best[q] >= 0.5) != (final >= 0.5)).sum())
        freeze(
            ids[q], best[q], d, avg[0], final, report, version="rank_first_balanced_difficulty", weight=0.25
        )
    (REPORT / "balanced.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v["transfer"]["net"] for k, v in heads.items()}, report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
