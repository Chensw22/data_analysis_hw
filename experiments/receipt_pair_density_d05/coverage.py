"""Count genuine-receipt and marginal hard votes among the still-unanimous booking errors."""

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.receipt_pair_density_d05.evaluate import REPORT, read
from experiments.receipt_pair_density_d05.interaction import forecast
from experiments.subclass_evidence_d05.coverage import remaining as prior
from scored_context_incumbent import ART, load_booking_conformity


def remaining():
    prev, held, vote, eligible = prior()
    ids, y, _, known, _ = load_booking_conformity()
    truth = y[known]
    np.testing.assert_array_equal(held, ids[: len(y)][known])
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    names = (
        "marginal_real",
        "marginal_permuted",
        "conditional_real",
        "conditional_permuted",
        "separate_blocks",
        "fitted_joint",
        "common_real",
        "common_permuted",
        "inferred_real",
        "inferred_permuted",
    )
    heads = np.full((len(names), len(held)), np.nan)
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        pos = np.searchsorted(np.flatnonzero(known), q)
        marginal, observed = read(f"fold{k}", ids, y, t, q)
        separate, common, inferred, direct, _ = forecast(f"fold{k}", ids, y, t, q)
        heads[:, pos] = np.stack([*marginal, *observed, separate, direct, *common, *inferred])
    assert np.isfinite(heads).all()
    dissent = (heads >= 0.5) != vote
    wrong = truth != vote

    def counts(mask):
        return dict(fixed=int((eligible & wrong & mask).sum()), harmed=int((eligible & ~wrong & mask).sum()))

    union = dissent.any(axis=0)
    report = dict(
        prior_errors=prev["remaining"],
        prior_correct=int((eligible & ~wrong).sum()),
        any_native=counts(union),
        primary=counts(dissent[[names.index("conditional_real"), names.index("common_real")]].any(0)),
        heads={name: counts(row) for name, row in zip(names, dissent)},
        remaining=int((eligible & wrong & ~union).sum()),
    )
    assert report["prior_errors"] == report["remaining"] + report["any_native"]["fixed"]
    return report, held, vote, eligible & ~union


if __name__ == "__main__":
    audit, *_ = remaining()
    (REPORT / "coverage.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit["any_native"], audit["remaining"], flush=True)
