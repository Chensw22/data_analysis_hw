"""Integrate over all labelled members of calibration and readout bookings."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_conformity_ranks_d04.crossfit import mean_odds
from experiments.booking_conformity_ranks_d04.run import OUT as PRIOR, rank_features, spacing
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "booking_weighted_ranks_d05"
REPORT = ROOT / "reports" / OUT.name


def rank(cal, ask, labels, cell, query_cell, weight):
    values = np.empty_like(ask)
    for label in (0, 1):
        for state in np.unique(query_cell):
            choose = (labels == label) & (cell == state)
            if weight[choose].sum() < 24:
                choose = labels == label
            order = np.argsort(cal[choose, label], kind="stable")
            score = cal[choose, label][order]
            cumulative = np.r_[0, np.cumsum(weight[choose][order])]
            sel = query_cell == state
            left = np.searchsorted(score, ask[sel, label], side="left")
            values[sel, label] = np.log((1 + cumulative[-1] - cumulative[left]) / (1 + cumulative[-1]))
    return np.c_[np.ones(len(values)), values]


def fit(x, offset, y, w):
    n = len(y)

    def objective(b):
        eta = offset[:n] + x[:n] @ b
        return w @ (np.logaddexp(0, eta) - eta * y) + 2 * (b @ b), x[:n].T @ (w * (expit(eta) - y)) + 4 * b

    solver = minimize(
        objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=140, ftol=1e-13)
    )
    assert solver.success
    return expit(offset[n:] + x[n:] @ solver.x)


def weights(groups):
    uniq, where, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1 / counts[where]
    np.testing.assert_allclose(np.bincount(where, weights=w), np.ones(len(uniq)))
    return w


def forecast(tag, ids, y, states):
    file = ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz"
    idx = pd.Index(ids)
    group = np.asarray([s[:4] for s in ids])
    with np.load(file) as g, np.load(PRIOR / f"{tag}.npz") as a, np.load(PRIOR / f"{tag}_reversed.npz") as b:
        train, q = g["train"], g["q"]
        coords = np.full((len(ids), g["coords"].shape[1]), np.nan)
        coords[np.r_[train, q]] = g["coords"]
        for first, second in (("donors", "donors"), ("calibration", "readout"), ("readout", "calibration")):
            np.testing.assert_array_equal(a[first], b[second])
        assert a["geometry"].item() == b["geometry"].item() == sha256(file)
        for rec in (a, b):
            np.testing.assert_array_equal(ids[q], rec["ids"])
        donors = idx.get_indexer(a["donors"])
        old_sets = [idx.get_indexer(a[key]) for key in ("calibration", "readout")]
        assert np.r_[donors, *old_sets].min() >= 0
        sets = [train[np.isin(group[train], group[r])] for r in old_sets]
        all_groups = [set(group[r]) for r in (donors, *sets, q)]
        assert all(not l.intersection(r) for j, l in enumerate(all_groups) for r in all_groups[j + 1 :])
        ask = np.r_[*sets, q]
        s, offset = spacing(coords, donors, y, ask)
        rr = [np.arange(len(sets[0])), np.arange(len(sets[0]), len(sets[0]) + len(sets[1]))]
        qq = np.arange(len(ask) - len(q), len(ask))
        lookup = pd.Index(ask)
        pred = []
        for role, rec in ((0, a), (1, b)):
            outputs = []
            for mode in ("representative", "all_weighted", "all_unweighted"):
                if mode == "representative":
                    cal, fitrows = [lookup.get_indexer(old_sets[j]) for j in (role, 1 - role)]
                else:
                    cal, fitrows = rr[role], rr[1 - role]
                wc, wf = (weights(group[ask[r]]) for r in (cal, fitrows))
                if mode == "all_unweighted":
                    wc, wf = np.full_like(wc, wc.mean()), np.full_like(wf, wf.mean())
                target = np.r_[fitrows, qq]
                inputs = (s[cal], s[target], y[ask[cal]], states[ask[cal]], states[ask[target]])
                x = rank(*inputs, wc)
                if mode == "representative":
                    np.testing.assert_allclose(x, rank_features(*inputs), rtol=1e-12, atol=1e-12)
                p = fit(x, offset[target], y[ask[fitrows]], wf)
                if mode == "representative":
                    np.testing.assert_allclose(rec["real"], p, atol=4e-7, rtol=1e-6)
                    p = rec["real"]
                outputs.append(p)
            pred.append(outputs)
    result = np.asarray(pred)
    np.savez_compressed(
        OUT / f"{tag}.npz",
        q=q,
        ids=ids[q],
        p=result,
        cal=ids[sets[0]],
        fit=ids[sets[1]],
        geometry=sha256(file),
    )
    return q, result


def main():
    ids, y, best, known, later = load_booking_conformity()
    f = pd.concat(
        [
            pd.read_csv(ROOT / f"data/raw/{s}.csv", usecols=["PassengerId", "HomePlanet", "CryoSleep"])
            for s in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(ids, f.PassengerId)
    states = (f.HomePlanet.fillna("?") + "/" + f.CryoSleep.map({True: "S", False: "A"}).fillna("?")).to_numpy(
        str
    )
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    n = len(y)
    oof = np.full((6, n), np.nan)
    report = dict(
        reference=59376537,
        folds={},
        method="Retain all eligible training members of precisely the existing calibration and readout bookings, in both role directions. Each booking has total mass one in the tail ranks and logistic likelihood. Donors, raw spacing statistic, ridge penalty and voting offset are unchanged. Compare one representative per booking and all passengers with uniform row weights rescaled to the same total. Transfer one quarter of the weighted-versus-representative log odds.",
        gate="Require positive five-fold transfer and native gain, nonnegative transfer versus the all-passenger uniform-weight version and nonnegative late net or three improving folds. At least one individual role direction must show a positive transfer.",
    )
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        q, p = forecast(tag, ids, y, states)
        old, new, uniform = mean_odds(*p)

        def adjust(a, b):
            return replay(best[q], a, b, 0.25, 1e-7)

        score = adjust(old, new)
        if k == "full":
            report["changed_on_test"] = int(((score >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(
                ids[q],
                best[q],
                old,
                new,
                score,
                report,
                version="rank_first_booking_weighted_ranks",
                weight=0.25,
            )
            return
        oof[:, q] = [
            score,
            adjust(old, uniform),
            old,
            new,
            adjust(p[0, 0], p[0, 1]),
            adjust(p[1, 0], p[1, 1]),
        ]
        report["folds"][k] = comparison(y[q], best[q], score)
        if k == 3:
            np.testing.assert_array_equal(np.isfinite(oof[0]), known)
            report["all"] = comparison(y[known], best[:n][known], oof[0, known])
            report["uniform"] = comparison(y[known], oof[1, known], oof[0, known])
            report["native"] = comparison(y[known], oof[2, known], oof[3, known])
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            report["directions"] = [
                comparison(y[known], best[:n][known], oof[j, known])["net"] for j in (4, 5)
            ]
            ok = (
                min(report[s]["net"] for s in ("all", "native")) > 0
                and report["uniform"]["net"] >= 0
                and max(report["directions"]) > 0
                and (report["later"]["net"] >= 0 or sum(f["net"] > 0 for f in report["folds"].values()) >= 3)
            )
            report["status"] = "eligible" if ok else "retired"
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(
                report["status"],
                [report[s]["net"] for s in ("all", "uniform", "native", "later")],
                report["directions"],
            )
            if not ok:
                return


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
