"""Evaluate the shared registration/composition interaction on its eligible booking population."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_pair_density_d05.interaction import interaction
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "receipt_composition_density_d05"
REPORT = ROOT / "reports" / OUT.name


def totals(ids):
    cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
    people = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{part}.csv", usecols=["PassengerId", *cols])
            for part in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(people.PassengerId, ids)
    return people[cols].sum(axis=1, min_count=5).to_numpy()


def forecast(tag, ids, y, t, q, total):
    eligible = np.isfinite(total) & (total > 0)
    support, q2 = t[eligible[t]], q[eligible[q]]
    with np.load(OUT / f"{tag}.npz") as z:
        for key, val in (
            ("t", support),
            ("labels", y[support]),
            ("q", q),
            ("ask", q2),
            ("ids", ids[q]),
            ("cuts", np.quantile(total[support], [0.25, 0.5, 0.75])),
        ):
            np.testing.assert_array_equal(z[key], val)
        np.testing.assert_array_equal(np.sort(z["donors"]), np.sort(ids[support]))
        raw = z["prob"].reshape(2, len(q2), 2, 2)
        a, b, d, j, agree = interaction(raw, z["prior"], *z["views"])
    return eligible[q], a, b, d, j, agree


def complete(active, a, b):
    base = np.full(len(active), 0.5)
    heads = np.full((len(b), len(active)), 0.5)
    base[active], heads[:, active] = a, b
    return base, heads


def main():
    ids, y, best, known, later = load_booking_conformity()
    total = totals(ids)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    old = np.full(len(y), np.nan)
    new, scores = (np.full((2, len(y)), np.nan) for _ in range(2))
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        active, a, b, *_ = forecast(f"fold{k}", ids, y, t, q, total)
        old[q[active]], new[:, q[active]] = a, b
        direct, heads = complete(active, a, b)
        scores[:, q] = replay(best[q], direct, heads, 0.25, 1e-7)
        np.testing.assert_array_equal(scores[:, q[~active]] >= 0.5, np.tile(best[q[~active]] >= 0.5, (2, 1)))
        report["folds"][str(k)] = comparison(y[q], best[q], scores[0, q])
    assert np.array_equal(np.isfinite(scores), np.tile(known, (2, 1)))
    for name, mask in (("overall", known), ("later", later)):
        target = mask & np.isfinite(old)
        report[name] = {
            arm: dict(
                native=comparison(y[target], old[target], new[i, target]),
                transfer=comparison(y[mask], best[: len(y)][mask], scores[i, mask]),
            )
            for i, arm in enumerate(("real", "permuted"))
        }
    net = report["overall"]["real"]["transfer"]["net"]
    report["full_fit"] = (
        net > 0
        and net > report["overall"]["permuted"]["transfer"]["net"]
        and report["later"]["real"]["transfer"]["net"] >= 0
    )
    if report["full_fit"] and (OUT / "full.npz").exists():
        q = np.arange(len(y), len(ids))
        active, a, b, *_ = forecast("full", ids, y, np.arange(len(y)), q, total)
        old, new = complete(active, a, b)
        pred = replay(best[q], old, new[0], 0.25, 1e-7)
        report["eligible_test"] = int(active.sum())
        report["test_changes"] = int(((pred >= 0.5) != (best[q] >= 0.5)).sum())
        freeze(
            ids[q],
            best[q],
            old,
            new[0],
            pred,
            report,
            version="rank_first_receipt_allocation_interaction",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(net, report["overall"]["permuted"]["transfer"]["net"], report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
