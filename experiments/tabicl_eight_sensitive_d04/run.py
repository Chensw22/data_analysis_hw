"""Isolate the native ensemble size in the label-sensitive regions of submission 59334900."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_class_name_geometry_d04.compare_scored import region_scores
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_nested_reliability_d04.run import native
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_label_sensitive

SOURCE = "tabicl_label_sensitive_distance_d04"
OUT = ART / "tabicl_eight_sensitive_d04"
REPORT = ROOT / "reports" / OUT.name


def main():
    torch.set_num_threads(1)
    ids, y, champion, known, later = load_label_sensitive()
    n = len(y)
    oof = np.full((3, n), np.nan)
    report = dict(reference=59334900, folds={},
                  method="Double the native TabICL ensemble from four to eight only in the scored label-sensitive regions. Keep the original 2048 training passengers, region assignment, features and seed. Replace the four-member term at its signed coefficient of one quarter.",
                  gate="Stop at two folds if both native and transferred pooled gains are nonpositive. At five folds require positive transferred accuracy, nonnegative native accuracy, and a nonnegative late fold or three improving folds.")
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        x, truth, roster, train, q, _, _, _, _ = inputs(tag)
        np.testing.assert_array_equal(ids, roster)
        np.testing.assert_array_equal(y, truth)
        plan = ART / SOURCE / f"{tag}_geometry.npz"
        with np.load(plan) as z:
            np.testing.assert_array_equal(z["q"], q)
            np.testing.assert_array_equal(z["train"], train)
            supports, routes = z["supports"][0], z["assignments"][0]
        old = region_scores(SOURCE, tag, 0, ids, y, q)
        new = np.full(len(q), np.nan)
        for c, support in enumerate(supports):
            mask = routes == c
            new[mask] = native(OUT / f"{tag}_{c}.npz", x, y, ids, support, q[mask], members=8)
        assert np.isfinite(new).all()
        score = replay(champion[q], old, new, .25, 1e-7)
        if k == "full":
            report["changed_vs_59334900"] = int(((score >= .5) != (champion[q] >= .5)).sum())
            report["source_geometry_sha256"] = sha256(plan)
            freeze(ids[q], champion[q], old, new, score, report, version="rank_first_eight_label_sensitive", weight=.25)
            return
        oof[:, q] = [old, new, score]
        obs = np.isfinite(oof[2])
        report["folds"][k] = dict(geometry_sha256=sha256(plan), delta=comparison(y[q], champion[q], score))
        report["all"] = comparison(y[obs], champion[:n][obs], oof[2, obs])
        report["native"] = comparison(y[obs], oof[0, obs], oof[1, obs])
        report["later"] = comparison(y[later], champion[:n][later], oof[2, later])
        delta, raw = report["all"]["net"], report["native"]["net"]
        stop = k == 0 and max(delta, raw) <= 0
        if k == 3:
            np.testing.assert_array_equal(obs, known)
            positive = sum(f["delta"]["net"] > 0 for f in report["folds"].values())
            stop = delta <= 0 or raw < 0 or (report["later"]["net"] < 0 and positive < 3)
        report["status"] = "retired" if stop else ("eligible" if k == 3 else "running")
        (REPORT / "results.json").write_text(json.dumps(report, indent=2)+"\n")
        print(tag, delta, raw, report["status"], flush=True)
        if stop:
            return


if __name__ == "__main__":
    for directory in (OUT, REPORT):
        directory.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
