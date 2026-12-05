"""Train lookahead trees from booking-held teacher log odds and measure residual transfer."""

import json
import subprocess
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.lookahead_boost_d05.run import (
    ART,
    OUT,
    REPORT,
    SEEDS,
    comparison,
    cut_library,
    data,
    design,
    fit,
    freeze,
    load_booking_conformity,
    remaining_panel,
    replay,
)
from kaggle_workflow import sha256


def teacher_offset(tag, t, q, ids):
    source = ART / "tabicl_support_prevalence_d04" / f"{tag}_teacher.npz"
    path = OUT / f"{tag}_held_teacher.npz"
    if not path.exists():
        subprocess.run(
            [str(ROOT / ".venv-tabpfn/bin/python"), "-Bu", str(Path(__file__).with_name("teacher.py")), tag],
            check=True,
        )
    with np.load(source) as ref, np.load(path) as z:
        np.testing.assert_array_equal(ref["support"], ids[t])
        np.testing.assert_array_equal(ref["train"], ids[t])
        np.testing.assert_array_equal(z["ids"], ids[q])
        assert z["source"].item() == sha256(source)
        return logit(np.r_[ref["scores"], z["p"]].clip(1e-7, 1 - 1e-7))


def main():
    ids, y, best, known, later = load_booking_conformity()
    frame, groups, size, *_ = data(ids)
    n = len(y)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        folds, res = z["folds"][0, :n], z["reserved"][:n]
    report = dict(
        reference=59376537,
        folds={},
        method="Start both boosting paths at CatBoost log odds instead of the global outcome rate. All training offsets exclude the passenger's booking and use only other outer training bookings. For outer queries, average the predictions from the three inner teachers. Fit the same 160 updates and three paired subspace seeds as the ordinary experiment, transferring one quarter of the lookahead correction relative to the teacher.",
        gate="Positive full-panel native and transferred accuracy over the teacher and incumbent; strictly better transfer than greedy residual trees, and nonnegative late transfer or three positive outer folds.",
    )
    oof = np.full((4, n), np.nan)
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        t = np.arange(n) if k == "full" else np.flatnonzero(~res & (folds != k))
        q = np.arange(n, len(ids)) if k == "full" else np.flatnonzero(known & (folds == k))
        initial = teacher_offset(tag, t, q, ids)
        cuts = cut_library(design(frame, t, size), t)
        predictions = []
        for seed in SEEDS:
            path = OUT / f"{tag}_residual_{seed}.npz"
            if not path.exists():
                values, _ = fit(cuts, t, q, y, seed, initial)
                temp = path.with_suffix(".tmp.npz")
                np.savez_compressed(temp, ids=ids[q], train=ids[t], initial=initial, logits=values)
                temp.replace(path)
            with np.load(path) as z:
                for key, v in (("train", ids[t]), ("ids", ids[q]), ("initial", initial)):
                    np.testing.assert_array_equal(z[key], v)
                predictions.append(z["logits"])
        base = expit(initial[len(t) :])
        greedy, optimal = expit(np.mean(predictions, axis=0))
        revised = replay(best[q], base, optimal, 0.25, 1e-7)
        ctrl = replay(best[q], base, greedy, 0.25, 1e-7)
        if k == "full":
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            report["changed_test"] = int(((revised >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(
                ids[q],
                best[q],
                base,
                optimal,
                revised,
                report,
                version="rank_first_residual_lookahead",
                weight=0.25,
            )
            return
        oof[:, q] = [revised, ctrl, base, optimal]
        report["folds"][k] = comparison(y[q], best[q], revised)
        print(tag, report["folds"][k]["net"], flush=True)
        if k == 3:
            np.testing.assert_array_equal(np.isfinite(oof[0]), known)
            report["all"] = comparison(y[known], best[:n][known], oof[0, known])
            report["control"] = comparison(y[known], oof[1, known], oof[0, known])
            report["native"] = comparison(y[known], oof[2, known], oof[3, known])
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            _, held, old, unanimous = remaining_panel()
            np.testing.assert_array_equal(held, ids[:n][known])
            wrong = old != y[known]
            dissent = (oof[3, known] >= 0.5) != old
            own = dissent & ((oof[2, known] >= 0.5) == old)
            report["coverage"] = dict(
                only_after_correction=int((unanimous & wrong & own).sum()),
                harmed=int((unanimous & ~wrong & own).sum()),
                unreached_initial=int((unanimous & wrong).sum()),
            )
            gains = [report[s]["net"] for s in ("all", "control", "native")]
            ok = min(gains) > 0 and (
                report["later"]["net"] >= 0 or sum(f["net"] > 0 for f in report["folds"].values()) >= 3
            )
            report["status"] = "eligible" if ok else "retired"
            (REPORT / "residual.json").write_text(json.dumps(report, indent=2) + "\n")
            print(report["status"], gains, report["later"]["net"], flush=True)
            if not ok:
                return


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
