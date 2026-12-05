"""Track new predictions from the complete forest family on the unresolved held bookings."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.lookahead_boost_d05.run import OUT, REPORT, SEEDS, load_booking_conformity, remaining_panel


def remaining_forests():
    previous, held, old, eligible = remaining_panel()
    ids, y, _, known, _ = load_booking_conformity()
    np.testing.assert_array_equal(ids[: len(y)][known], held)
    wrong = y[known] != old
    assert previous["remaining"] == (eligible & wrong).sum() == 396
    ix = pd.Index(held)
    votes = {}

    def put(name, ids, pred):
        slots = ix.get_indexer(ids)
        assert len(slots) == len(np.unique(slots)) and slots.min() >= 0
        a = votes.setdefault(name, np.full(len(held), np.nan))
        assert np.isfinite(pred).all() and np.isnan(a[slots]).all()
        a[slots] = pred

    for k in range(5):
        for stage in ("", "residual_"):
            views = []
            for seed in SEEDS:
                with np.load(OUT / f"fold{k}_{stage}{seed}.npz") as z:
                    views.append(z["logits"])
                    rows = z["ids"]
            for name, p in zip(("greedy", "lookahead"), np.mean(views, axis=0)):
                put(stage + name, rows, p >= 0)
        with np.load(OUT / f"fold{k}_held_teacher.npz") as z:
            put("teacher", z["ids"], z["p"] >= 0.5)
        views = []
        for role in (0, 1):
            with np.load(OUT / f"fold{k}_honest_{role}.npz") as z:
                np.testing.assert_array_equal(z["ids"], rows)
                views.append(z["logits"])
        for name, p in zip(("original_halves", "same_refit", "separate_refit"), np.mean(views, axis=0)):
            put(name, rows, p >= 0)
    assert all(np.isfinite(x).all() for x in votes.values())
    dissent = {name: (x != old) for name, x in votes.items()}

    def count(s):
        return dict(corrected=int((eligible & s & wrong).sum()), harmed=int((eligible & s & ~wrong).sum()))

    any_vote = np.logical_or.reduce(list(dissent.values()))
    report = dict(
        prior_unreached=396,
        all_forecasts=count(any_vote),
        remaining=int((eligible & wrong & ~any_vote).sum()),
        individual={k: count(v) for k, v in dissent.items()},
        ordinary_lookahead_only=count(dissent["lookahead"] & ~dissent["greedy"]),
        residual_lookahead_only=count(
            dissent["residual_lookahead"] & ~(dissent["teacher"] | dissent["residual_greedy"])
        ),
        separate_refit_only=count(
            dissent["separate_refit"] & ~(dissent["original_halves"] | dissent["same_refit"])
        ),
        scope="Retrospective coverage on the 396 missed passengers and corresponding previously unanimous correct predictions; every arm includes the full five held folds. Union counts include the comparison arms.",
    )
    return report, held, old, eligible & ~any_vote


def main():
    report, _, _, _ = remaining_forests()
    (REPORT / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        report["all_forecasts"],
        report["remaining"],
        report["residual_lookahead_only"],
        report["separate_refit_only"],
    )


if __name__ == "__main__":
    main()
