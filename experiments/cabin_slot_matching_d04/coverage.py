"""Audit cabin reconstruction on passengers every previous model classified the same way."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.cabin_slot_matching_d04.matching import OUT, REPORT
from experiments.error_coverage_d04.new_families_afternoon import coverage
from scored_context_incumbent import load_label_sensitive


def support_coverage(held, joined, unanimous, wrong, decision):
    forecasts = np.full((len(held), 3, 3), np.nan)
    study = json.loads((REPORT / "support_forecasts.json").read_text())
    assert study["status"] in ("eligible", "retired")
    for k in study["folds"]:
        for arm, name in enumerate(("peer", "reconstructed", "displaced")):
            with np.load(OUT / f"fold{k}_supports_{name}.npz") as z:
                rows = np.array([joined[pid] for pid in z["ids"]])
                p = np.column_stack([z["native"], z["boosted"]])
                assert np.isnan(forecasts[rows, arm]).all()
                forecasts[rows, arm, :2] = p
                forecasts[rows, arm, 2] = expit(logit(p.clip(1e-7, 1 - 1e-7)).mean(axis=1))
    eligible = unanimous & np.isfinite(forecasts[:, 0, 0])
    result = dict(previously_unreached_in_scope=int((eligible & wrong).sum()), folds=list(study["folds"]))
    for j, model in enumerate(("tabicl", "catboost", "pooled")):
        base, revised, displaced = (forecasts[:, a, j] >= 0.5 for a in range(3))
        new_vote = eligible & (revised != decision)
        physical = new_vote & (base == decision) & (displaced == decision)
        result[model] = dict(
            any_repairs=int((new_vote & wrong).sum()),
            any_harms=int((new_vote & ~wrong).sum()),
            unique_to_true_support_repairs=int((physical & wrong).sum()),
            unique_to_true_support_harms=int((physical & ~wrong).sum()),
        )
    return result


def main():
    inventory, observed, decision, unanimous = coverage()
    previous = json.loads((ROOT / "reports/error_coverage_d04/afternoon_native_families.json").read_text())
    assert inventory == previous
    ids, y, _, known, _ = load_label_sensitive()
    np.testing.assert_array_equal(observed, ids[: len(y)][known])
    wrong = y[known] != decision
    assert (wrong & unanimous).sum() == 404
    joined = {pid: i for i, pid in enumerate(observed)}
    counts = {}
    for source, recovered in (("forecast", 1), ("joint_forecast", 2)):
        values = np.full((len(observed), 2, 3), np.nan)
        for k in range(5):
            with np.load(OUT / f"fold{k}_{source}.npz") as z:
                q = np.array([joined[pid] for pid in z["ids"]])
                assert np.isnan(values[q]).all()
                per_model = z["p"][[0, recovered]].transpose(2, 0, 1)
                values[q, :, :2] = per_model
                values[q, :, 2] = expit(logit(per_model.clip(1e-7, 1 - 1e-7)).mean(axis=2))
        eligible = np.isfinite(values[:, 0, 0]) & unanimous
        result = dict(previously_unreached_in_scope=int((eligible & wrong).sum()))
        for j, model in enumerate(("tabicl", "catboost", "pooled")):
            base, revised = (values[:, arm, j] >= 0.5 for arm in range(2))
            new_view = eligible & (revised != decision)
            exclusive = new_view & (base == decision)
            result[model] = dict(
                any_repairs=int((new_view & wrong).sum()),
                any_harms=int((new_view & ~wrong).sum()),
                exclusive_repairs=int((exclusive & wrong).sum()),
                exclusive_harms=int((exclusive & ~wrong).sum()),
            )
        counts[source] = result
    report = dict(
        prior_unreached=404,
        counts=counts,
        support_only=support_coverage(observed, joined, unanimous, wrong, decision),
        scope="Use the frozen passenger order and consensus of the earlier coverage audit. Among its remaining unanimous rows, count native predictions disagreeing after imputation. The exclusive counts also require the corresponding booking-peer-only forecast to have agreed with the historical decision. Only passengers for whom the reconstruction experiment has actual predictions are eligible.",
    )
    (REPORT / "error_coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(counts)


if __name__ == "__main__":
    main()
