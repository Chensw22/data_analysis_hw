"""Refit with the reconstructed registry and keep the fact that the original cabin was missing."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.cabin_slot_matching_d04.forecast import cat_frame, imputed_tables
from experiments.cabin_slot_matching_d04.matching import OUT, REPORT
from experiments.catboost_single_missing_d03.run import fit
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_row_representation_d03.run import estimator
from kaggle_workflow import sha256
from scored_context_incumbent import load_label_sensitive


def main():
    torch.set_num_threads(1)
    ids, y, best, known, later = load_label_sensitive()
    n = len(y)
    oof = np.full((5, n), np.nan)
    report = dict(
        reference=59334900,
        folds={},
        sources={f: sha256(OUT / f) for f in ("joint_structural.csv", "joint_planet.csv")},
        method="Refit both the four-view native TabICL and the ordinary CatBoost using all globally invariant planet-compatible cabin fields and an explicit original-cabin-missing feature. In the same fitted models vary only the query's recovered cabin: booking-companion information alone, structural constraints alone, the full joint constraints, or the matched displaced result. Transfer half the equal-model log-odds contrast against the companion-only baseline.",
        gate="Require positive transferred accuracy against both the scored parent and displaced recovery; also require nonnegative improvement against the structural-only transfer and a nonnegative late fold or three positive folds.",
    )
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        x, truth, roster, train, q, anchor, _, _, _ = inputs(tag)
        np.testing.assert_array_equal(ids, roster)
        np.testing.assert_array_equal(y, truth)
        struct, _ = imputed_tables(x, ids, "joint_structural.csv")
        joint, can = imputed_tables(x, ids, "joint_planet.csv")
        assert struct[0].equals(joint[0])
        tables = [joint[0], struct[1], joint[1], joint[2]]
        for t in tables:
            t["CabinOriginallyMissing"] = x.Deck.isna().astype(float)
        ask = q[can[q]]
        path = OUT / f"{tag}_joint_forecast.npz"
        if not path.exists():
            icl = estimator(4, False)
            icl.fit(tables[2].iloc[anchor], y[anchor])
            cat = fit(cat_frame(tables[2]), y, train)
            p = np.stack(
                [
                    [icl.predict_proba(t.iloc[ask])[:, 1], cat.predict_proba(cat_frame(t.iloc[ask]))[:, 1]]
                    for t in tables
                ]
            )
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                temp,
                ids=ids[ask],
                q=q,
                train=ids[train],
                anchor=ids[anchor],
                p=p,
                sources=list(report["sources"].values()),
            )
            temp.replace(path)
        with np.load(path) as z:
            for key, v in (
                ("ids", ids[ask]),
                ("q", q),
                ("train", ids[train]),
                ("anchor", ids[anchor]),
                ("sources", list(report["sources"].values())),
            ):
                np.testing.assert_array_equal(z[key], v)
            p = z["p"]
        assert p.shape == (4, 2, len(ask)) and np.isfinite(p).all()
        pooled = np.full((4, len(q)), 0.5)
        pooled[:, can[q]] = expit(logit(p.clip(1e-7, 1 - 1e-7)).mean(axis=1))
        structural, score, placebo = [replay(best[q], pooled[0], a, 0.5, 1e-7) for a in pooled[1:]]
        if k == "full":
            report["changed_vs_59334900"] = int(((score >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(
                ids[q],
                best[q],
                pooled[0],
                pooled[2],
                score,
                report,
                version="rank_first_joint_cabin_reconstruction",
            )
            return
        oof[:, q] = [score, structural, placebo, pooled[0], pooled[2]]
        report["folds"][k] = dict(affected=len(ask), delta=comparison(y[q], best[q], score))
        if k == 3:
            np.testing.assert_array_equal(np.isfinite(oof[0]), known)
            report["all"] = comparison(y[known], best[:n][known], oof[0, known])
            report["structural"] = comparison(y[known], oof[1, known], oof[0, known])
            report["displaced"] = comparison(y[known], oof[2, known], oof[0, known])
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            sel = can[:n] & known
            report["native_on_recovered"] = comparison(y[sel], oof[3, sel], oof[4, sel])
            positive = sum(f["delta"]["net"] > 0 for f in report["folds"].values())
            ok = (
                min(report[v]["net"] for v in ("all", "displaced")) > 0
                and report["structural"]["net"] >= 0
                and (report["later"]["net"] >= 0 or positive >= 3)
            )
            report["status"] = "eligible" if ok else "retired"
            (REPORT / "joint_forecasts.json").write_text(json.dumps(report, indent=2) + "\n")
            print(
                report["status"],
                report["all"]["net"],
                report["displaced"]["net"],
                report["structural"]["net"],
                flush=True,
            )
            if not ok:
                return


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
