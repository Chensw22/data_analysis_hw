"""Rebuild every hard decision, and describe where new native votes recur in both partitions."""
from pathlib import Path
import hashlib
import json
import sys
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np

from experiments.gradient_context_d06.coverage import remaining_cohort
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.receipt_index_directions_d05.run import get_rows

OUT = ROOT / "artifacts/ydf_hellinger_forest_d06"
REPORT = ROOT / "reports" / OUT.name


def main():
    data = json.loads((REPORT / "results.json").read_text())
    ids, y, members, known, late = load_members()
    rows = np.flatnonzero(known)
    frozen, held, vote, eligible = remaining_cohort()
    np.testing.assert_array_equal(held, ids[rows])
    assert frozen == json.loads((ROOT / "reports/gradient_context_d06/coverage.json").read_text())
    wrong = eligible & (y[rows] != vote)
    right = eligible & (y[rows] == vote)
    assert (wrong.sum(), right.sum()) == (138, 2681)
    audit = {"frozen_common_errors": int(wrong.sum()), "frozen_common_correct": int(right.sum())}
    by_role = {}
    for key, prefix in (("historical", "fold"), ("alternate", "alt")):
        p = np.full((3, len(y)), np.nan)
        reference = np.full(len(y), np.nan)
        histograms = [Counter() for _ in range(3)]
        for k in range(5):
            tag = f"{prefix}{k}"
            path = OUT / f"{tag}.npz"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == data[key]["files"][tag]
            t, q = get_rows(tag)
            with np.load(path) as z:
                np.testing.assert_array_equal(q, z["q"]); np.testing.assert_array_equal(t, z["t"])
                np.testing.assert_array_equal(ids[q], z["ids"]); np.testing.assert_array_equal(y[t], z["labels"])
                assert not set(ids[t].astype("U4")) & set(ids[q].astype("U4"))
                arms = z["arm"]
                p[:, q] = z["p"]
            ref = references(tag, ids, y, members.mean(0))
            reference[q] = ref["scored" if prefix == "fold" else "four_model"]
            for i, arm in enumerate(arms):
                histograms[i].update(data[key]["tree_checks"][tag][arm]["root_active_terms"])
        selected = np.flatnonzero(np.isfinite(reference))
        np.testing.assert_array_equal(selected, rows if prefix == "fold" else np.arange(len(y)))
        ref_ok = (reference[selected] >= .5) == y[selected]
        by_role[key] = p[:, rows] >= .5
        audit[key] = {}
        for i, arm in enumerate(arms):
            counts = data[key]["overall"][arm]
            for method, probabilities in (("native", p[i]), ("blend", (0.7 * reference + 0.3 * p[i]))):
                good = (probabilities[selected] >= .5) == y[selected]
                assert (counts[method]["repairs"], counts[method]["harms"]) == (
                    int((good & ~ref_ok).sum()), int((~good & ref_ok).sum())
                )
            disagrees = by_role[key][i] != vote
            audit[key][arm] = {
                "new_correct_votes_among_138": int((wrong & disagrees).sum()),
                "new_incorrect_votes_among_2681": int((right & disagrees).sum()),
                "root_terms_all_trees": dict(histograms[i]),
            }
    audit["stable_in_both_partitions"] = {}
    for i, arm in enumerate(arms):
        recurrent = (by_role["historical"][i] != vote) & (by_role["alternate"][i] != vote)
        audit["stable_in_both_partitions"][arm] = {"correct_opposition_among_138": int((recurrent & wrong).sum()),
                                                   "incorrect_opposition_among_2681": int((recurrent & right).sum())}
    (REPORT / "review.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit["stable_in_both_partitions"]))


if __name__ == "__main__":
    main()
