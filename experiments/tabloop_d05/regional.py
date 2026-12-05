"""Apply the recurrent and untied models to identical six-region contexts."""

from pathlib import Path
import json
import sys

import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_class_name_geometry_d04.compare_scored import CONTROL, region_scores
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabloop_d05.evaluate import OUT, REPORT, read
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity


def inputs(tag, ids, y, q):
    base, head = read(tag, ids, y, q)
    local = region_scores(CONTROL, tag, 0, ids, y, q)
    with np.load(ART / CONTROL / f"{tag}_geometry.npz") as z:
        supports, route = z["supports"][0], z["assignments"][0]
        np.testing.assert_array_equal(q, z["q"])
    recurrent = np.full(len(q), np.nan)
    for c, s in enumerate(supports):
        mask = route == c
        with np.load(OUT / f"{tag}_region{c}.npz") as z:
            for key, val in (("q", q[mask]), ("ids", ids[q[mask]]), ("training", ids[s]), ("targets", y[s])):
                np.testing.assert_array_equal(z[key], val)
            np.testing.assert_array_equal(z["depths"], [6])
            recurrent[mask] = z["p"][0]
    assert np.isfinite(recurrent).all()

    def relative(region, ordinary):
        return expit(logit(region.clip(1e-7, 1 - 1e-7)) - logit(ordinary.clip(1e-7, 1 - 1e-7)))

    return ((relative(local, base), relative(recurrent, head[6]), 0.25), (local, recurrent, 0.5))


def main():
    ids, y, best, known, later = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f = z["folds"][0, : len(y)]
    scores = np.full((2, len(y)), np.nan)
    before = np.full(len(y), np.nan)
    after = before.copy()
    report = dict(reference=59376537, protocol=sha256(REPORT / "regional_protocol.json"), folds={})
    for k in (4, 0, 1, 2, 3):
        q = np.flatnonzero(known & (f == k))
        rows = inputs(f"fold{k}", ids, y, q)
        before[q], after[q], _ = rows[1]
        for i, (a, b, w) in enumerate(rows):
            scores[i, q] = replay(best[q], a, b, w, 1e-7)
        report["folds"][str(k)] = [comparison(y[q], best[q], s[q]) for s in scores]
    np.testing.assert_array_equal(np.isfinite(scores), np.tile(known, (2, 1)))
    for name, mask in (("all", known), ("later", later)):
        report[name] = [comparison(y[mask], best[: len(y)][mask], s[mask]) for s in scores]
    report["native"] = comparison(y[known], before[known], after[known])
    from experiments.receipt_exception_d05.coverage import remaining

    _, held, vote, eligible = remaining()
    np.testing.assert_array_equal(held, ids[: len(y)][known])
    dissent = eligible & ((after[known] >= 0.5) != vote)
    wrong = y[known] != vote
    report["panel"] = dict(fixed=int((dissent & wrong).sum()), harmed=int((dissent & ~wrong).sum()))
    picks = [i for i in range(2) if report["all"][i]["net"] > 0 and report["later"][i]["net"] >= 0]
    report["full_fit"] = bool(picks)
    if picks and (OUT / "full_region5.npz").is_file():
        q = np.arange(len(y), len(ids))
        a, b, w = inputs("full", ids, y, q)[picks[0]]
        final = replay(best[q], a, b, w, 1e-7)
        report["test_changes"] = int(((final >= 0.5) != (best[q] >= 0.5)).sum())
        freeze(ids[q], best[q], a, b, final, report, version="rank_first_regional_recurrence", weight=w)
    (REPORT / "regional.json").write_text(json.dumps(report, indent=2) + "\n")
    print([m["net"] for m in report["all"]], report["native"]["net"], report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
