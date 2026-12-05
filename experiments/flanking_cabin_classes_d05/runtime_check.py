"""Check whether using the identical inference batches changes any transferred hard decision."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.flanking_cabin_classes_d05.evaluate import read, OUT, REPORT
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity


def main():
    ids, y, best, known, _ = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    report = {}
    for k in (*range(5), "full"):
        if k == "full":
            tag, t, q = "full", np.arange(len(y)), np.arange(len(y), len(ids))
        else:
            tag, t, q = f"fold{k}", np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        old, primary, valid, _, (direct, marg, cond) = read(tag, ids, y, t, q)
        with np.load(OUT / f"{tag}_runtime.npz") as z:
            np.testing.assert_array_equal(z["q"], q)
            np.testing.assert_array_equal(z["ids"], ids[q])
            assert z["source"].item() == sha256(ART / "tabicl_four_view_d03" / f"{tag}_ordinary.npz")
            before = z["p"]
        move = shared_delta(odds(direct) - odds(before), odds(cond) - odds(marg))
        move[:, ~valid] = 0
        same = replay(best[q], before, expit(odds(before) + move), 0.25, 1e-7)
        used = replay(best[q], old, primary[0], 0.25, 1e-7)
        report[tag] = dict(
            rows=len(q),
            max_base_difference=float(abs(old - before).max()),
            base_decisions=int(((old >= 0.5) != (before >= 0.5)).sum()),
            max_transfer_difference=float(abs(used - same).max()),
            transfer_decisions=[int(v) for v in ((used >= 0.5) != (same >= 0.5)).sum(1)],
        )
        np.testing.assert_array_equal(same >= 0.5, used >= 0.5)
    (REPORT / "runtime_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["full"], flush=True)


if __name__ == "__main__":
    main()
