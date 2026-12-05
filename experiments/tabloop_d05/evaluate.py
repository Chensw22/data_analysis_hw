"""Evaluate the fixed recurrent model, its matched-depth control, and the public-trial eligibility."""

from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "tabloop_d05"
REPORT = ROOT / "reports" / OUT.name
VERSION = "rank_first_recurrent_tabular"


def read(tag, ids, y, q):
    with np.load(ART / "tabicl_row_representation_d03" / f"{tag}_geometry.npz") as geom:
        train, anchor = geom["train"], geom["anchor"]
        assert len(np.unique(anchor)) == 2048 and np.isin(anchor, train).all()
        np.testing.assert_array_equal(q, geom["query"])
    with np.load(OUT / f"{tag}_loop.npz") as z:
        for key, a in (("training", ids[anchor]), ("targets", y[anchor]), ("q", q), ("ids", ids[q])):
            np.testing.assert_array_equal(z[key], a)
        assert z["weight"].item() == "e9fab30ccbe042bb2984b548a6c01b9c3aff48b592f758e65ce57a95d1f2c328"
        p = dict(zip(z["depths"], z["p"]))
    with np.load(ART / "tabicl_four_view_d03" / f"{tag}_ordinary.npz") as z:
        np.testing.assert_array_equal(z["query"], q)
        old = z["p"]
    return old, p


def main(complete):
    ids, y, best, known, later = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f = z["folds"][0, : len(y)]
    banks = np.full((3, len(y)), np.nan)
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={})
    for k in (4, 0, 1, 2, 3) if complete else (4, 0):
        q = np.flatnonzero(known & (f == k))
        direct, head = read(f"fold{k}", ids, y, q)
        banks[0, q], banks[1, q] = direct, head[6]
        if 3 in head:
            banks[2, q] = head[3]
        report["folds"][str(k)] = comparison(y[q], best[q], replay(best[q], direct, head[6], 0.5, 1e-7))

    def stats(mask, k):
        d = banks[0, mask]
        p = banks[k, mask]
        return dict(
            native=comparison(y[mask], d, p),
            transfer=comparison(y[mask], best[: len(y)][mask], replay(best[: len(y)][mask], d, p, 0.5, 1e-7)),
        )

    pilot = np.isfinite(banks[2])
    report["pilot"] = {str(depth): stats(pilot, k) for depth, k in ((6, 1), (3, 2))}
    primary = report["pilot"]["6"]
    eligible = (
        primary["native"]["net"] / primary["native"]["rows"] >= -0.015 and primary["transfer"]["net"] >= -4
    )
    report["pilot_eligible"] = eligible
    if complete:
        np.testing.assert_array_equal(np.isfinite(banks[1]), known)
        from experiments.receipt_exception_d05.coverage import remaining

        _, held, vote, eligible_rows = remaining()
        np.testing.assert_array_equal(held, ids[: len(y)][known])
        wrong = vote != y[known]
        dissent = (banks[1, known] >= 0.5) != vote
        report["unanimous"] = dict(
            fixed=int((wrong & eligible_rows & dissent).sum()),
            harmed=int((~wrong & eligible_rows & dissent).sum()),
        )
        report["all"] = stats(known, 1)
        report["later"] = stats(later, 1)
        eligible |= report["all"]["transfer"]["net"] > 0 and report["later"]["transfer"]["net"] >= -1
    report["eligible"] = eligible
    if eligible and (OUT / "full_loop.npz").exists():
        q = np.arange(len(y), len(ids))
        d, p = read("full", ids, y, q)
        final = replay(best[q], d, p[6], 0.5, 1e-7)
        report["test_changes"] = int(((best[q] >= 0.5) != (final >= 0.5)).sum())
        prior = ART / ("proposal_" + VERSION) / "prediction_packet.npz"
        if prior.exists():
            with np.load(prior) as z:
                for key, val in (("ids", ids[q]), ("parent", best[q]), ("old", d), ("new", p[6])):
                    np.testing.assert_array_equal(z[key], val)
        else:
            freeze(ids[q], best[q], d, p[6], final, report, version=VERSION, weight=0.5)
    (REPORT / ("results.json" if complete else "pilot.json")).write_text(json.dumps(report, indent=2) + "\n")
    print(
        report["pilot_eligible"],
        report["eligible"],
        primary["native"]["net"],
        primary["transfer"]["net"],
        report.get("test_changes"),
        flush=True,
    )


if __name__ == "__main__":
    main("--complete" in sys.argv)
