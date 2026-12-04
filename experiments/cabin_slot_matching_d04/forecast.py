"""Measure the change in held-booking predictions when compulsory cabin fields are restored."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.cabin_slot_matching_d04.matching import OUT, REPORT
from experiments.catboost_single_missing_d03.run import CATEGORIES, fit
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_row_representation_d03.run import estimator
from kaggle_workflow import sha256
from scored_context_incumbent import load_label_sensitive


def imputed_tables(x, ids, filename="inferred.csv"):
    fields = ["Deck", "Side", "CabinNumber"]
    recovered = pd.read_csv(OUT / filename).set_index("PassengerId").reindex(ids)
    recovered.loc[recovered.CabinNumber < 0, "CabinNumber"] = np.nan
    valid = recovered[fields].notna().any(axis=1).to_numpy()
    rows = np.flatnonzero(valid)
    assert x.iloc[rows][fields].isna().all().all()
    # Both arms begin with every field that has a single recorded value among
    # other passengers in the booking. A compulsory field then supersedes it.
    baseline = x.copy()
    groups = np.array([s[:4] for s in ids])
    for key in fields:
        pool = x[key].groupby(groups)
        first = pool.transform("first")
        determined = x[key].isna() & pool.transform("nunique").eq(1)
        baseline.loc[determined, key] = first[determined]
    state = (x.HomePlanet.fillna("?").astype(str) + "/" + x.CryoSleep.fillna("?").astype(str)).to_numpy(str)
    key = np.array(
        [state[i] + "/" + "".join(np.where(recovered.iloc[i][fields].notna(), "1", "0")) for i in rows]
    )
    shift = rows.copy()
    rng = np.random.default_rng(441)
    for cell in sorted(set(key)):
        order = rng.permutation(np.flatnonzero(key == cell))
        shift[order] = rows[np.roll(order, 1)]
    tables = [baseline]
    for selection in (rows, shift):
        t = baseline.copy()
        for k in fields:
            values = recovered[k].to_numpy()[selection]
            use = pd.notna(values)
            t.loc[rows[use], k] = values[use]
        tables.append(t)
    return tables, valid


def cat_frame(x):
    x = x.copy()
    for c in CATEGORIES:
        x[c] = x[c].fillna("__MISSING__").astype(str)
    return x


def main():
    torch.set_num_threads(1)
    ids, y, best, known, later = load_label_sensitive()
    n = len(y)
    oof = np.full((4, n), np.nan)
    report = dict(
        reference=59334900,
        folds={},
        imputation_sha256=sha256(OUT / "inferred.csv"),
        method="Recover only fields invariant across every complete cabin-slot matching. For the affected passengers, start with the unique observed fields of booking companions. Apply the new information to the queries of an unchanged four-view TabICL fit and unchanged 450-tree CatBoost fit. Compare to reassigning the recovered fields within planet, sleep and field-availability cells. Average each pair of model log odds and transfer half the change. Both models train only on the original measured fields.",
        gate="Require a positive five-fold transfer against the current best and the displaced-field transfer, with a nonnegative later fold or three positive folds.",
    )
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        x, truth, roster, train, q, anchor, _, _, _ = inputs(tag)
        np.testing.assert_array_equal(ids, roster)
        np.testing.assert_array_equal(y, truth)
        tables, has = imputed_tables(x, ids)
        mask = has[q]
        ask = q[mask]
        path = OUT / f"{tag}_forecast.npz"
        if not path.exists():
            icl = estimator(4, False)
            icl.fit(x.iloc[anchor], y[anchor])
            booster = fit(cat_frame(x), y, train)
            p = np.stack(
                [
                    [
                        icl.predict_proba(t.iloc[ask])[:, 1],
                        booster.predict_proba(cat_frame(t.iloc[ask]))[:, 1],
                    ]
                    for t in tables
                ]
            )
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                temp,
                ids=ids[ask],
                q=q,
                anchor=ids[anchor],
                train=ids[train],
                p=p,
                source=report["imputation_sha256"],
            )
            temp.replace(path)
        with np.load(path) as z:
            for name, v in (
                ("ids", ids[ask]),
                ("q", q),
                ("anchor", ids[anchor]),
                ("train", ids[train]),
                ("source", report["imputation_sha256"]),
            ):
                np.testing.assert_array_equal(z[name], v)
            p = z["p"]
        assert p.shape == (3, 2, len(ask)) and np.isfinite(p).all()
        local = np.full((3, len(q)), 0.5)
        local[:, mask] = expit(logit(p.clip(1e-7, 1 - 1e-7)).mean(axis=1))
        score = replay(best[q], local[0], local[1], 0.5, 1e-7)
        control = replay(best[q], local[0], local[2], 0.5, 1e-7)
        if k == "full":
            report["changed_vs_59334900"] = int(((best[q] >= 0.5) != (score >= 0.5)).sum())
            freeze(
                ids[q],
                best[q],
                local[0],
                local[1],
                score,
                report,
                version="rank_first_compulsory_cabin_fields",
            )
            return
        oof[:, q] = [score, control, local[0], local[1]]
        report["folds"][k] = dict(affected=len(ask), delta=comparison(y[q], best[q], score))
        if k == 3:
            np.testing.assert_array_equal(known, np.isfinite(oof[0]))
            report["all"] = comparison(y[known], best[:n][known], oof[0, known])
            report["control"] = comparison(y[known], oof[1, known], oof[0, known])
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            eligible = known & has[:n]
            report["raw_on_recovered"] = comparison(y[eligible], oof[2, eligible], oof[3, eligible])
            positive = sum(f["delta"]["net"] > 0 for f in report["folds"].values())
            ok = min(report[v]["net"] for v in ("all", "control")) > 0 and (
                report["later"]["net"] >= 0 or positive >= 3
            )
            report["status"] = "eligible" if ok else "retired"
            (REPORT / "forecasts.json").write_text(json.dumps(report, indent=2) + "\n")
            print(report["status"], report["all"]["net"], report["control"]["net"], flush=True)
            if not ok:
                return


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
