"""Measure how far a query lies beyond the local training context used for its forecast."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.causilo_cluster_context_d02.geometry import distances
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_joint_4096_d05.capacity_interval import forecasts
from experiments.causilo_joint_4096_d05 import run as joint
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows, odds
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

REPORT = ROOT / "reports/causilo_context_radius_d06"


def radius_scores(tag, x, ids, y):
    t, q = get_rows(tag)
    rows, _, long, _, short, _ = forecasts(tag, ids, y)
    np.testing.assert_array_equal(q, rows)
    d, assignment, radius = distances(x, t, q, query_radius=True)
    weight = np.empty(len(q))
    perm = np.arange(len(q))
    rng = np.random.default_rng(60459)
    with np.load(joint.OUT / f"{tag}.npz") as z:
        np.testing.assert_array_equal(z["route"], assignment)
        for c in np.unique(assignment):
            idx = np.flatnonzero(assignment == c)
            ordered = np.argsort(d[:, c], kind="stable")
            np.testing.assert_array_equal(z["pools"][c], np.sort(t[ordered[:4096]]))
            with np.load(joint.ART / "causilo_four_member_context_d02" / f"{tag}_cluster{c}.npz") as older:
                np.testing.assert_array_equal(older["train"], np.sort(t[ordered[:2048]]))
            rank = np.searchsorted(d[ordered, c], radius[idx], side="right")
            weight[idx] = np.clip((rank - 2048) / 2048, 0, 1)
            perm[idx] = rng.permutation(idx)
    dz = odds(long) - odds(short)
    improved = expit(odds(short) + np.vstack((weight, weight[perm])) * dz)
    return q, short, improved, weight


def main():
    ids, y, members, known, later = load_members()
    center = members.mean(0)
    x, labels, _, roster = load_manifest()
    np.testing.assert_array_equal(ids, roster)
    np.testing.assert_array_equal(y, labels)
    results = np.full((4, len(y)), np.nan)
    record = dict(protocol=sha256(REPORT / "protocol.json"), folds={})
    for k in range(5):
        q, b, new, weight = radius_scores(f"fold{k}", x, ids, y)
        results[:, q] = np.vstack((b, new, weight))
        record["folds"][str(k)] = comparison(y[q], center[q], replay(center[q], b, new[0], .25, 1e-7))
    np.testing.assert_array_equal(np.isfinite(results), np.broadcast_to(known, results.shape))
    for scope, q in (("overall", np.flatnonzero(known)), ("later", np.flatnonzero(later))):
        b, real, sham, weight = results[:, q]
        record[scope] = dict(inner=int((weight == 0).sum()), shell=int(((0 < weight) & (weight < 1)).sum()),
                             outer=int((weight == 1).sum()))
        for name, p in (("actual", real), ("shuffled", sham)):
            record[scope][name] = dict(native=comparison(y[q], b, p),
                                       transfer=comparison(y[q], center[q], replay(center[q], b, p, .25, 1e-7)))
    total = record["overall"]
    native = total["actual"]["native"]
    record["full_fit"] = (total["actual"]["transfer"]["net"] > max(0, total["shuffled"]["transfer"]["net"])
                          and record["later"]["actual"]["transfer"]["net"] >= 0
                          and (native["net"] > 0 or native["after_log_loss"] < native["before_log_loss"]))
    if record["full_fit"] and (joint.OUT / "full.npz").exists():
        q, b, new, _ = radius_scores("full", x, ids, y)
        np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
        p = replay(center[q], b, new[0], .25, 1e-7)
        freeze(ids[q], center[q], b, new[0], p, record, version="rank_first_context_radius", weight=.25)
    (REPORT / "results.json").write_text(json.dumps(record, indent=2) + "\n")
    print(total["shell"], total["outer"], total["actual"]["transfer"]["net"],
          total["shuffled"]["transfer"]["net"], record["full_fit"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
