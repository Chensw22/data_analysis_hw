"""Compare the effect of increasing in-context sample size inside and outside a region."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_graph_variation_d05.export_tied_mean import load_members, MEMBERS
from experiments.causilo_full_control_d03.run import comparison, load_test, load_validation
from experiments.causilo_joint_4096_d05.capacity_interval import forecasts
from experiments.causilo_joint_4096_d05 import run as joint
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_index_directions_d05.run import odds
from experiments.receipt_heterogeneity_d05.evaluate import shared_delta
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

REPORT = ROOT / "reports/causilo_capacity_interaction_d06"


def estimate(tag, ids, y, global_small, global_full, local_narrow):
    q, _, long, sampled, narrow, _ = forecasts(tag, ids, y)
    np.testing.assert_array_equal(narrow, local_narrow[q])
    with np.load(joint.OUT / f"{tag}.npz") as z:
        n, route = len(z["t"]), z["route"]
    weight = (2048 ** -.5 - 4096 ** -.5) / (2048 ** -.5 - n ** -.5)
    assert n > 4096 and 0 < weight < 1
    pop = weight * (odds(global_full[q]) - odds(global_small[q]))
    local = odds(long) - odds(sampled)
    rng = np.random.default_rng(92315)
    order = np.arange(len(q))
    for region in np.unique(route):
        rows = np.flatnonzero(route == region)
        ranked = rows[np.argsort(global_small[q[rows]], kind="stable")]
        for block in np.array_split(ranked, (len(rows) + 31) // 32):
            order[block] = rng.permutation(block)
    np.testing.assert_array_equal(np.sort(order), np.arange(len(q)))
    delta = np.stack([local - pop, local - pop[order], shared_delta(local, pop)])
    return q, sampled, expit(odds(sampled) + delta), weight


def main():
    ids, y, members, known, later = load_members()
    pool = members.mean(axis=0)
    active = np.flatnonzero(known)
    training = load_validation(ids, y, known)[:3]
    test = load_test(ids, len(y))
    sources = [np.r_[past, full] for past, full in zip(training, test, strict=True)]
    out = np.full((4, len(y)), np.nan)
    report = dict(protocol=sha256(REPORT / "protocol.json"), folds={}, scales={})
    for k in range(5):
        tag = f"fold{k}"
        q, base, new, weight = estimate(tag, ids, y, *sources)
        out[:, q] = np.vstack((base, new))
        report["folds"][tag] = comparison(y[q], pool[q], replay(pool[q], base, new[0], .25, 1e-7))
        report["scales"][tag] = weight
    np.testing.assert_array_equal(np.isfinite(out), np.broadcast_to(known, out.shape))
    names = ("interaction", "shuffled", "shared")
    for scope, q in (("overall", active), ("later", np.flatnonzero(later))):
        b, *p = out[:, q]
        native = {name: comparison(y[q], b, v) for name, v in zip(names, p, strict=True)}
        scores = {}
        for ref, h in zip((*MEMBERS, "mean"), (*members, pool), strict=True):
            scores[ref] = {name: comparison(y[q], h[q], replay(h[q], b, v, .25, 1e-7))
                           for name, v in zip(names, p, strict=True)}
        report[scope] = dict(native=native, transfer=scores)
    mean = report["overall"]["transfer"]["mean"]
    native = report["overall"]["native"]["interaction"]
    report["full_fit"] = (mean["interaction"]["net"] > max(0, mean["shuffled"]["net"])
                          and report["later"]["transfer"]["mean"]["interaction"]["net"] >= 0
                          and (native["net"] > 0 or native["after_log_loss"] < native["before_log_loss"]))
    if report["full_fit"] and (joint.OUT / "full.npz").exists():
        q, b, new, weight = estimate("full", ids, y, *sources)
        np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
        report["scales"]["full"] = weight
        p = replay(pool[q], b, new[0], .25, 1e-7)
        freeze(ids[q], pool[q], b, new[0], p, report, version="rank_first_capacity_interaction", weight=.25)
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v["net"] for k, v in mean.items()}, report["full_fit"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
