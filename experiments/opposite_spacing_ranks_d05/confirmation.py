"""Isolate the class-membership effect across two donor models after subtracting their own controls."""

from functools import partial
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_conformity_ranks_d04.crossfit import mean_odds
from experiments.local_receipt_geometry_d05.run import (
    ART,
    PRIOR,
    comparison,
    forecast,
    freeze,
    load_booking_conformity,
    replay,
)
from experiments.opposite_spacing_ranks_d05.run import exclusion
from experiments.opposite_spacing_ranks_d05.tree import OUT as TREE, teacher_offset

WEAK = ART / "opposite_spacing_ranks_d05"
REPORT = ROOT / "reports" / WEAK.name


def run():
    ids, y, parent, known, later = load_booking_conformity()
    df = pd.concat(
        [
            pd.read_csv(ROOT / f"data/raw/{part}.csv", usecols=["PassengerId", "HomePlanet", "CryoSleep"])
            for part in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(ids, df.PassengerId)
    state = (
        df.HomePlanet.fillna("?") + "/" + df.CryoSleep.map({True: "S", False: "A"}).fillna("?")
    ).to_numpy(str)
    n = len(y)
    report = dict(
        reference=59376537,
        folds={},
        method="Subtract each donor model's own permuted-calibration log odds from its genuine opposite-class spacing log odds. Use the mean residual only where the neighbor-vote and CatBoost residuals have the same sign, and add one quarter of it to the parent. Compare against either donor alone, the unfiltered mean and a control that reassigns the CatBoost residual within planet/sleep/incumbent-probability decile. Distinct from transferring either augmented readout versus its base, because even the control carries information about the opposite spacing.",
        gate="Require positive transfer, a gain over reassigned residuals, a positive native real-versus-control gain after equal model pooling, nonnegative transfer against both single models and the unfiltered mean, no late decline and at least two improving folds.",
    )
    oof = np.full((7, n), np.nan)
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        with np.load(PRIOR / f"{tag}.npz") as original_plan:
            q = original_plan["q"]
        real, sham = [], []
        for directory, offset in ((WEAK, None), (TREE, teacher_offset)):
            path = directory / f"{tag}.npz"
            if not path.exists():
                forecast(
                    tag,
                    ids,
                    y,
                    state,
                    measure=None,
                    out=directory,
                    donor_offset=offset,
                    calibrators=(partial(exclusion, real=True), partial(exclusion, real=False)),
                )
            with np.load(path) as z:
                np.testing.assert_array_equal(q, z["q"])
                np.testing.assert_array_equal(z["ids"], ids[q])
                real.append(z["native"])
                sham.append(z["displaced"])
        delta = logit(np.clip(real, 1e-7, 1 - 1e-7)) - logit(np.clip(sham, 1e-7, 1 - 1e-7))
        a, b = delta
        original = (a + b) / 2
        keep = np.where(a * b > 0, original, 0)
        rng = np.random.default_rng(441)
        cell = np.char.add(
            np.char.add(state[q], "/"), np.minimum((parent[q] * 10).astype(int), 9).astype(str)
        )
        perm = b.copy()
        for v in np.unique(cell):
            use = np.flatnonzero(cell == v)
            perm[use] = rng.permutation(b[use])
        placebo = np.where(a * perm > 0, (a + perm) / 2, 0)
        middle = np.full(len(q), 0.5)

        def transfer(v):
            return replay(parent[q], middle, expit(v), 0.25, 1e-7)

        score = transfer(keep)
        if k == "full":
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            report["changed_test"] = int(((score >= 0.5) != (parent[q] >= 0.5)).sum())
            freeze(
                ids[q],
                parent[q],
                middle,
                expit(keep),
                score,
                report,
                version="rank_first_confirmed_exclusion",
                weight=0.25,
            )
            return
        oof[:, q] = [
            score,
            transfer(a),
            transfer(b),
            transfer(original),
            transfer(placebo),
            mean_odds(*real),
            mean_odds(*sham),
        ]
        report["folds"][k] = comparison(y[q], parent[q], score)
        if k == 3:
            np.testing.assert_array_equal(known, np.isfinite(oof[0]))

            def cmp(base, new):
                return comparison(y[known], base[known], new[known])

            report["all"] = cmp(parent[:n], oof[0])
            for j, name in enumerate(("neighbor", "tree", "unfiltered", "displaced"), 1):
                report[name] = cmp(oof[j], oof[0])
            report["native"] = cmp(oof[6], oof[5])
            report["later"] = comparison(y[later], parent[:n][later], oof[0, later])
            keep_candidate = (
                min(report[v]["net"] for v in ("all", "displaced", "native")) > 0
                and min(report[v]["net"] for v in ("neighbor", "tree", "unfiltered", "later")) >= 0
                and sum(f["net"] > 0 for f in report["folds"].values()) >= 2
            )
            report["status"] = "eligible" if keep_candidate else "retired"
            (REPORT / "confirmation.json").write_text(json.dumps(report, indent=2) + "\n")
            print(
                report["status"],
                [
                    report[v]["net"]
                    for v in ("all", "displaced", "native", "neighbor", "tree", "unfiltered", "later")
                ],
            )
            if not keep_candidate:
                return


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
