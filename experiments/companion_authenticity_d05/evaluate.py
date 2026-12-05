"""Replay the independent, joint, and observed-versus-exchanged companion models."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_pair_density_d05.interaction import interaction
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

FAMILY = "companion_authenticity_d05"
OUT = ART / FAMILY
REPORT = ROOT / "reports" / FAMILY


def read(tag, ids, y, t, q):
    with np.load(OUT / f"{tag}.npz") as z:
        s, active = z["support"], z["active"]
        for key, val in (("ids", ids[q]), ("q", q), ("labels", y[s])):
            np.testing.assert_array_equal(z[key], val)
        assert np.isin(s, t).all() and np.isin(active, q).all()
        np.testing.assert_array_equal(np.sort(z["donors"]), np.sort(ids[s]))
        assert not (z["donors"].astype("U4") == ids[s].astype("U4")).any()
        raw = z["prob"].reshape(2, len(active), 2, 2)
        old, heads, ratio, joint, agree = interaction(raw, z["prior"], *z["views"])
        marginal = raw[:, :, 1].sum(2)
        observed = raw[:, :, 1, 1] / raw[:, :, :, 1].sum(2)
        return active, old, heads, ratio, joint, agree, marginal, observed, int(z["omitted"])


def main():
    ids, y, best, known, late = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    old = np.full(len(y), np.nan)
    single = old.copy()
    heads, odds, raw, obs, scores = (np.full((2, len(y)), np.nan) for _ in range(5))
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={}, omitted={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        ix, a, b, c, d, _, m, g, n = read(f"fold{k}", ids, y, t, q)
        old[ix], heads[:, ix], odds[:, ix], single[ix], raw[:, ix], obs[:, ix] = a, b, c, d, m, g
        scores[:, q] = best[q]
        scores[:, ix] = replay(best[ix], a, b, 0.25, 1e-7)
        report["folds"][str(k)] = comparison(y[ix], best[ix], scores[0, ix])
        report["omitted"][str(k)] = n
    np.testing.assert_array_equal(np.isfinite(scores), np.tile(known, (2, 1)))
    valid = np.isfinite(old)
    for phase, mask in (("overall", known), ("later", late)):
        m = valid & mask
        report[phase] = {
            arm: dict(
                native=comparison(y[m], old[m], heads[i, m]),
                density=comparison(y[m], old[m], odds[i, m]),
                independent_to_joint=comparison(y[m], old[m], single[m]),
                authenticity=comparison(y[m], raw[i, m], obs[i, m]),
                transfer=comparison(y[mask], best[: len(y)][mask], scores[i, mask]),
            )
            for i, arm in enumerate(("real", "permuted"))
        }
    n = report["overall"]["real"]["transfer"]["net"]
    report["full_fit"] = (
        n > max(0, report["overall"]["permuted"]["transfer"]["net"])
        and report["later"]["real"]["transfer"]["net"] >= 0
    )
    if report["full_fit"] and (OUT / "full.npz").exists():
        q = np.arange(len(y), len(ids))
        ix, a, b, *_ = read("full", ids, y, np.arange(len(y)), q)
        before, after = np.full(len(q), 0.5), np.full(len(q), 0.5)
        pos = np.searchsorted(q, ix)
        before[pos], after[pos] = a, b[0]
        score = replay(best[q], before, after, 0.25, 1e-7)
        report.update(eligible_test=len(ix), test_changes=int(((score >= 0.5) != (best[q] >= 0.5)).sum()))
        freeze(
            ids[q],
            best[q],
            before,
            after,
            score,
            report,
            version="rank_first_companion_authenticity",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(n, report["overall"]["permuted"]["transfer"]["net"], report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
