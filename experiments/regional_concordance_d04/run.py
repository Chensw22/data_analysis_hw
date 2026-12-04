"""Measure regional evidence that three frozen classifiers independently agree on."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tababax_probe_d03.run import read_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_v11_context_d04 import run as tabicl
from experiments.tabpfn_v2_matched_regions_d04 import run as tabpfn
from scored_context_incumbent import load_crossed_region, load_eight_region, representation_contexts

REPORT = ROOT / "reports/regional_concordance_d04"
METHOD = ("On the exact same support rosters, get local-minus-ordinary log odds from TabICL v2, "
          "TabICL v1.1 and original TabPFN v2. Where all three direction signs agree, add one "
          "quarter of the smallest absolute effect in that direction to scored submission 59326492.")
GATE = ("Require positive pooled accuracy against both the scored parent and a matched control "
        "that permutes the two additional model contrasts jointly within validation fold, region "
        "and booking size. Require a nonnegative late result or at least three improved folds.")


def contrast(ordinary, local):
    return logit(np.clip(local, 1e-7, 1-1e-7)) - logit(np.clip(ordinary, 1e-7, 1-1e-7))


def common_component(main, other):
    terms = np.vstack([main, other])
    direction = np.sign(terms[0])
    agreement = (np.sign(terms) == direction).all(axis=0)
    return np.where(agreement, direction * np.abs(terms).min(axis=0), 0.)


def main():
    import torch
    torch.set_num_threads(1)
    torch.mps.set_per_process_memory_fraction(.5)
    ids, y, parent, known, late = load_crossed_region()
    n = len(y)
    eight_ids, _, eight, _, _ = load_eight_region()
    np.testing.assert_array_equal(eight_ids, ids)
    contexts = list(representation_contexts(ids, n, known))
    group = np.array([p[:4] for p in ids])
    _, inv, counts = np.unique(group, return_inverse=True, return_counts=True)
    sizes = counts[inv]
    oof = np.full((2, n), np.nan)
    report = dict(method=METHOD, gate=GATE, reference=59326492, folds={})
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        x, truth, batch_ids, support, query = read_rows(k)
        np.testing.assert_array_equal(y, truth)
        np.testing.assert_array_equal(ids, batch_ids)
        q, ordinary, local = contexts[-1 if k == "full" else k]
        np.testing.assert_array_equal(q, query)
        np.testing.assert_array_equal(replay(eight[q], ordinary, local, .5, 1e-7), parent[q])
        main_effect = contrast(ordinary, local)
        effects = []
        groups = []
        for family in (tabicl, tabpfn):
            a, b, assignment = tabicl.matched_forecast(family.native, family.OUT, tag, x, y, ids, support, q)
            effects.append(contrast(a, b))
            groups.append(assignment)
        np.testing.assert_array_equal(*groups)
        effects = np.vstack(effects)
        before = np.full(len(q), .5)
        common = common_component(main_effect, effects)
        after = expit(common)
        score = replay(parent[q], before, after, .25, 1e-7)
        if k == "full":
            report["changed_vs_59326492"] = int(((score>=.5) != (parent[q]>=.5)).sum())
            freeze(ids[q], parent[q], before, after, score, report,
                   version="rank_first_three_family_regional_concordance", weight=.25)
            return
        rng = np.random.default_rng(441 + k)
        order = np.arange(len(q))
        strata = np.column_stack([groups[0], sizes[q]])
        for cell in np.unique(strata, axis=0):
            rows = np.flatnonzero((strata == cell).all(axis=1))
            order[rows] = rng.permutation(rows)
        np.testing.assert_array_equal(strata[order], strata)
        np.testing.assert_array_equal(np.sort(order), np.arange(len(q)))
        shuffled = common_component(main_effect, effects[:, order])
        placebo = replay(parent[q], before, expit(shuffled), .25, 1e-7)
        oof[:, q] = [score, placebo]
        report["folds"][k] = dict(agreement_rows=int((common != 0).sum()),
                                  delta=comparison(y[q], parent[q], score),
                                  placebo=comparison(y[q], placebo, score))
        if k == 3:
            np.testing.assert_array_equal(np.isfinite(oof[0]), known)
            report["all"] = comparison(y[known], parent[:n][known], oof[0, known])
            report["vs_placebo"] = comparison(y[known], oof[1, known], oof[0, known])
            report["vs_eight"] = comparison(y[known], eight[:n][known], oof[0, known])
            report["later"] = comparison(y[late], parent[:n][late], oof[0, late])
            improved = sum(v["delta"]["net"] > 0 for v in report["folds"].values())
            eligible = (min(report[key]["net"] for key in ("all", "vs_placebo")) > 0
                        and (report["later"]["net"] >= 0 or improved >= 3))
            report["status"] = "eligible" if eligible else "retired"
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(report["status"], report["all"]["net"], report["vs_placebo"]["net"], flush=True)
            if not eligible:
                return


if __name__ == "__main__":
    REPORT.mkdir(exist_ok=True)
    main()
