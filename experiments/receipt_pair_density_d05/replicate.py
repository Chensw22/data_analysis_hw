"""Retain only registration/receipt interaction evidence shared by both independent matchings."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_pair_density_d05.interaction import OUT, REPORT, forecast
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity


def shared(tag, ids, y, t, q):
    old, first, *_ = forecast(tag, ids, y, t, q)
    again, second, *_ = forecast(tag, ids, y, t, q, second=True)
    np.testing.assert_array_equal(old, again)
    with np.load(OUT / f"{tag}.npz") as a, np.load(OUT / f"{tag}_second.npz") as b:
        same = (a["donors"] == b["donors"]).sum().item()
        assert same < len(t)
    # Compare relative to the same factorized distribution.
    base = logit(old.clip(1e-7, 1 - 1e-7))
    da, db = [logit(v.clip(1e-7, 1 - 1e-7)) - base for v in (first, second)]
    delta = np.where(da * db > 0, np.sign(da) * np.minimum(abs(da), abs(db)), 0)
    return old, np.stack((first, second, expit(base + delta))), same


def main():
    ids, y, best, known, later = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    scores = np.full((3, 2, len(y)), np.nan)
    report = dict(
        reference=59376537, protocol=sha256(REPORT / "replication_protocol.json"), folds={}, same_donors={}
    )
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        a, b, same = shared(f"fold{k}", ids, y, t, q)
        scores[:, :, q] = replay(best[q], a, b, 0.25, 1e-7)
        report["folds"][str(k)] = comparison(y[q], best[q], scores[2, 0, q])
        report["same_donors"][str(k)] = dict(rows=len(t), same=same)
    assert np.array_equal(np.isfinite(scores), np.broadcast_to(known, scores.shape))
    for name, mask in (("overall", known), ("later", later)):
        report[name] = {
            m: {
                arm: comparison(y[mask], best[: len(y)][mask], scores[i, j, mask])
                for j, arm in enumerate(("real", "permuted"))
            }
            for i, m in enumerate(("first", "second", "shared"))
        }
    prev = json.loads((REPORT / "interaction.json").read_text())
    for name in ("overall", "later"):
        for arm in ("real", "permuted"):
            assert report[name]["first"][arm] == prev[name][arm]["transfer"]
    nets = report["overall"]
    report["full_fit"] = (
        nets["second"]["real"]["net"] > 0
        and nets["shared"]["real"]["net"] > max(0, nets["shared"]["permuted"]["net"])
        and report["later"]["shared"]["real"]["net"] >= 0
    )
    if report["full_fit"] and (OUT / "full_second.npz").exists():
        q = np.arange(len(y), len(ids))
        base, new, same = shared("full", ids, y, np.arange(len(y)), q)
        score = replay(best[q], base, new[2, 0], 0.25, 1e-7)
        report["test_changes"] = int(((score >= 0.5) != (best[q] >= 0.5)).sum())
        freeze(
            ids[q],
            best[q],
            base,
            new[2, 0],
            score,
            report,
            version="rank_first_replicated_receipt_interaction",
            weight=0.25,
        )
    (REPORT / "replication.json").write_text(json.dumps(report, indent=2) + "\n")
    print([(v["real"]["net"], v["permuted"]["net"]) for v in nets.values()], report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
