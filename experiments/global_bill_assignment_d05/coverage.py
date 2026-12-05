"""Audit independent billing, pretrained and booking-geometry votes on previously unanimous cases."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.global_bill_assignment_d05.run import OUT, REPORT, table
from experiments.kumo_booking_regions_d05.run import scores
from experiments.lookahead_boost_d05.coverage import remaining_forests
from scored_context_incumbent import ART, load_booking_conformity


def remaining():
    previous, held, old, eligible = remaining_forests()
    ids, y, _, known, _ = load_booking_conformity()
    np.testing.assert_array_equal(held, ids[: len(y)][known])
    wrong = y[known] != old
    assert previous["remaining"] == (eligible & wrong).sum() == 392
    allowed = table(ids)[3][: len(y)][known]
    index = pd.Index(held)
    votes = {}

    def add(name, passengers, p):
        a = votes.setdefault(name, np.full(len(held), np.nan))
        slot = index.get_indexer(passengers)
        assert np.isfinite(p).all() and min(slot) >= 0 and len(set(slot)) == len(slot)
        assert np.isnan(a[slot]).all()
        a[slot] = p >= 0.5

    for k in range(5):
        tag = f"fold{k}"
        q, ordinary, real, sham = scores(tag, ids, y)
        for name, pred in zip(
            ("kumo_ordinary", "kumo_real", "kumo_sham"), (ordinary, real, sham), strict=True
        ):
            add(name, ids[q], pred)
        with np.load(OUT / f"{tag}.npz") as z:
            np.testing.assert_array_equal(q, z["q"])
            for name, p in zip(
                ("bill_blind", "bill_independent", "bill_sequence", "bill_global"), z["pred"], strict=True
            ):
                add(name, z["ids"], p)
        for name, directory in (
            ("bisector", "paired_booking_boundary_d05"),
            ("walk", "booking_neighbor_walk_d05"),
            ("joint", "joint_spacing_ranks_d05"),
            ("exclusion", "opposite_spacing_ranks_d05"),
            ("tree_exclusion", "tree_opposite_spacing_d05"),
        ):
            with np.load(ART / directory / f"{tag}.npz") as z:
                np.testing.assert_array_equal(ids[q], z["ids"])
                for key in ("old", "native", "displaced"):
                    add(name + "_" + key, ids[q], z[key])
    for name, a in votes.items():
        np.testing.assert_array_equal(
            np.isfinite(a), allowed if name.startswith("bill_") else np.ones_like(allowed)
        )
    dissent = {name: np.isfinite(a) & (a != old) for name, a in votes.items()}

    def count(flag):
        return dict(
            corrected=int((eligible & wrong & flag).sum()), harmed=int((eligible & ~wrong & flag).sum())
        )

    spatial = np.logical_or.reduce(
        [dissent[name + "_native"] for name in ("bisector", "walk", "joint", "exclusion", "tree_exclusion")]
    )
    native = [dissent["kumo_real"], dissent["bill_global"], spatial]
    multiple = np.sum(native, axis=0) >= 2
    any_vote = np.logical_or.reduce(list(dissent.values()))
    report = dict(
        previously_unreached=392,
        any_forecast=count(any_vote),
        remaining=int((eligible & wrong & ~any_vote).sum()),
        primary_union=count(np.logical_or.reduce(native)),
        two_primary_families=count(multiple),
        individual={name: count(flag) for name, flag in dissent.items()},
        scope="Retrospective coverage. Each model is evaluated only where it issued a held prediction. Distinct primary families are Kumo real geometry, globally normalized bill assignment and the booking readouts (bisectors, two-step votes, joint spacings and opposite-class spacing with either donor offset). The all-forecast union also includes their controls and the assignment-blind billing prior.",
    )
    return report, held, old, eligible & ~any_vote


if __name__ == "__main__":
    summary, *_ = remaining()
    (REPORT / "coverage.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        summary["any_forecast"],
        summary["primary_union"],
        summary["two_primary_families"],
        summary["remaining"],
    )
