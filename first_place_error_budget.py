"""Measure the repair coverage a first-place-sized improvement would require."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
REPORT = ROOT / "reports/rank_first"


def main():
    official = json.loads((REPORT / "official.json").read_text())
    reference = official["leaders"][0]["score"]
    frame = pd.concat([pd.read_csv(ROOT / "data/official" / f"{split}.csv")
                       for split in ("train", "test")], ignore_index=True)
    with np.load(ART / "dec02_route_archived_corrections/actions.npz") as archive:
        ids, y, parent, bank = (archive[k] for k in ("ids", "y", "parent", "full"))
        assert bank.dtype == bool and bank.shape == (len(ids), 28)
    n = len(y)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n].to_numpy(bool))
    with np.load(ART / "dec02_audit_collision_marginals_and_sleeper_risk/aligned.npz") as masks:
        for key, expected in (("ids", ids), ("y", y), ("parent", parent)):
            np.testing.assert_array_equal(masks[key], expected)
        known = masks["early"] | masks["later"]
    submitted = pd.read_csv(ART / "proposal_d01_replicated_missing_receipts/submission.csv")
    np.testing.assert_array_equal(submitted.PassengerId, ids[n:])
    np.testing.assert_array_equal(submitted.Transported, parent[n:])
    wrong = parent[:n] != y
    uncovered = ~bank[:n].any(axis=1)
    personal = frame[["RoomService", "Spa", "VRDeck"]].gt(0).any(axis=1)
    retail = frame[["FoodCourt", "ShoppingMall"]].gt(0).any(axis=1)
    strata = np.select([frame.CryoSleep.eq(True), personal & retail, personal, retail],
                       ["sleep", "mixed_spending", "personal_only", "retail_only"], default="remaining_zero")
    strata = np.where((strata == "sleep") & frame.HomePlanet.eq("Earth"), "sleep_earth", strata)

    def summarize(mask):
        local = known & mask[:n]
        misses = wrong & local
        return dict(comparable=int(local.sum()), errors=int(misses.sum()),
                    errors_never_corrected=int((misses & uncovered).sum()), test_rows=int(mask[n:].sum()))

    overall = summarize(np.ones(len(frame), bool))
    max_misses = int(overall["comparable"] - math.ceil(reference * overall["comparable"]))
    oracle = overall["comparable"] - overall["errors_never_corrected"]
    result = dict(leader_snapshot=official["observed_at"], reference_score=reference, **overall,
                  local_error_allowance_to_match_rate=max_misses,
                  net_repairs_needed_locally=overall["errors"]-max_misses,
                  oracle_correct=oracle, oracle_accuracy=oracle/overall["comparable"],
                  missing_repairs_even_with_oracle=overall["errors_never_corrected"]-max_misses,
                  strata={s:summarize(strata == s) for s in np.unique(strata)},
                  interpretation="Only bounds the 28 archived stable edits plus unchanged incumbent on this reused labelled panel. Individual oracle choices use truth. No test labels or score-derived labels are used.")
    assert sum(part["errors_never_corrected"] for part in result["strata"].values()) == overall["errors_never_corrected"]
    (REPORT / "error_budget.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
