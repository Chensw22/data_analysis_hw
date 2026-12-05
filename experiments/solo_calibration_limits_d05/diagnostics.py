"""Summarize each independent guide and observed calibration in the teacher's probability tails."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay


def main():
    out = ART / "solo_calibration_limits_d05"
    report_dir = ROOT / "reports" / out.name
    ids, y, parent, known, late = load_booking_conformity()
    _, g, count = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    active = known & (count[g[: len(y)]] == 1)
    ps = np.full((2, 2, len(y)), np.nan)
    base = np.full((2, len(y)), np.nan)
    teacher, primary, original = (np.full(len(y), np.nan) for _ in range(3))
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as zak:
        f = zak["folds"][0, : len(y)]
    for k in range(5):
        ix = np.flatnonzero(active & (f == k))
        tag = f"fold{k}"
        with np.load(out / f"{tag}.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[ix])
            assert z["protocol"].item() == sha256(report_dir / "protocol.json")
            assert z["source"].item() == sha256(ART / "tabicl_support_prevalence_d04" / f"{tag}_teacher.npz")
            base[:, ix], ps[:, :, ix] = z["base"], z["native"]
            teacher[ix], primary[ix], original[ix] = z["teacher"], z["head"][0], z["pooled"]
    report = {"individual_guides": {}, "teacher_probability_ranges": {}}
    for k in range(2):
        report["individual_guides"][str(k)] = {}
        for arm, s in enumerate(("real", "permuted")):
            a, b = base[k, active], ps[arm, k, active]
            report["individual_guides"][str(k)][s] = dict(
                native=comparison(y[active], a, b),
                transfer=comparison(
                    y[active], parent[: len(y)][active], replay(parent[: len(y)][active], a, b, 0.25, 1e-7)
                ),
            )
    bins = (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
    for lo, hi in zip(bins, bins[1:]):
        mask = active & (teacher >= lo) & (teacher < hi)
        report["teacher_probability_ranges"][f"{lo:g} to {hi:g}"] = dict(
            rows=int(mask.sum()),
            observed=float(y[mask].mean()),
            teacher=float(teacher[mask].mean()),
            unconditional=float(original[mask].mean()),
            conditional=float(primary[mask].mean()),
            native=comparison(y[mask], original[mask], primary[mask]),
        )
    assert sum(v["rows"] for v in report["teacher_probability_ranges"].values()) == active.sum()
    (report_dir / "diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
