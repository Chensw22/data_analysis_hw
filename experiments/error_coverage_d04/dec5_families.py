"""Count genuinely new votes from the mixed-spend and booking experiments on the frozen panel."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.error_coverage_d04.new_families_afternoon import coverage
from experiments.booking_conformity_ranks_d04.crossfit import mean_odds
from scored_context_incumbent import ART, load_booking_conformity


def remaining_panel():
    earlier, rows, old, mask = coverage()
    idx = pd.Index(rows)
    prior = json.loads((ROOT / "reports/error_coverage_d04/afternoon_native_families.json").read_text())
    assert earlier == prior
    ids, y, best, known, _ = load_booking_conformity()
    np.testing.assert_array_equal(ids[: len(y)][known], rows)
    wrong = old != y[known]
    assert (wrong & mask).sum() == 404
    casts = {}

    def put(name, ids, p):
        slots = idx.get_indexer(ids)
        assert slots.min() >= 0 and len(np.unique(slots)) == len(slots) and np.isfinite(p).all()
        arr = casts.setdefault(name, np.full(len(rows), np.nan))
        assert np.isnan(arr[slots]).all()
        arr[slots] = p

    put("best", rows, best[: len(y)][known])
    for k in range(5):
        for arm in ("constant", "receipt_slope", "displaced_slope"):
            with np.load(ART / "bart_receipt_slope_d04" / f"fold{k}_{arm}_441.npz") as z:
                put("bart_" + arm, z["query"], z["p"].mean(1))
        with np.load(ART / "local_receipt_geometry_d05" / f"fold{k}.npz") as z:
            for key in ("old", "native", "displaced"):
                put("plane_" + key, z["ids"], z[key])
        with np.load(ART / "booking_weighted_ranks_d05" / f"fold{k}.npz") as z:
            for key, p in zip(("old", "weighted", "uniform"), mean_odds(*z["p"])):
                put("book_" + key, z["ids"], p)
        with np.load(ART / "all_donor_members_d05" / f"fold{k}.npz") as z:
            for key, p in zip(("old", "distinct", "duplicates"), z["p"][:, 0]):
                put("donor_" + key, z["ids"], p)
        with np.load(ART / "receipt_conditional_ranks_d05" / f"fold{k}.npz") as z:
            for key, p in zip(("old", "conditional", "displaced"), z["p"]):
                put("receipt_" + key, z["ids"], p)
        for model, filename, new_ix in (("simple", "forecast", 1), ("joint", "joint_forecast", 2)):
            with np.load(ART / "cabin_slot_matching_d04" / f"fold{k}_{filename}.npz") as z:
                for a in (0, new_ix):
                    p = z["p"][a]
                    for model_name, v in (
                        ("tabicl", p[0]),
                        ("catboost", p[1]),
                        ("average", expit(logit(p.clip(1e-7, 1 - 1e-7)).mean(0))),
                    ):
                        put(f"cabin_{model}_{a}_{model_name}", z["ids"], v)
    dissent = {name: np.isfinite(v) & ((v >= 0.5) != old) for name, v in casts.items()}

    def counts(flag):
        return dict(corrected=int((mask & wrong & flag).sum()), harmed=int((mask & ~wrong & flag).sum()))

    signal = {
        key: dissent[real] & ~dissent[base] & ~dissent[control]
        for key, real, base, control in (
            ("bart", "bart_receipt_slope", "bart_constant", "bart_displaced_slope"),
            ("planes", "plane_native", "plane_old", "plane_displaced"),
            ("weighted", "book_weighted", "book_old", "book_uniform"),
            ("donors", "donor_distinct", "donor_old", "donor_duplicates"),
            ("receipts", "receipt_conditional", "receipt_old", "receipt_displaced"),
        )
    }
    union = np.logical_or.reduce(list(dissent.values()))
    report = dict(
        prior=404,
        union=counts(union),
        remaining=int((mask & wrong & ~union).sum()),
        unique_against_both_controls={k: counts(v) for k, v in signal.items()},
        individual={k: counts(v) for k, v in dissent.items()},
        scope="Retrospective union of the named predictions only, including the constant and displaced controls, on the previously frozen unresolved panel. Unobserved predictions cast no vote. Individual coverage selects the correct direction using held labels after prediction and is not an attainable validation score.",
    )
    return report, rows, old, mask & ~union


def main():
    report, _, _, _ = remaining_panel()
    (ROOT / "reports/error_coverage_d04/dec5_families.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["union"], report["remaining"], report["unique_against_both_controls"])


if __name__ == "__main__":
    main()
