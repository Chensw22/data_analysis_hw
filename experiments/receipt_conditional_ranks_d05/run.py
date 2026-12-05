"""Shrink receipt-stratified tail ranks towards the scored planet and sleep distribution."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_conformity_ranks_d04.crossfit import mean_odds
from experiments.booking_conformity_ranks_d04.run import OUT as PRIOR, rank_features, readout, spacing
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "receipt_conditional_ranks_d05"
REPORT = ROOT / "reports" / OUT.name


def conditional(score, cal, test, labels, state, phenotype, base):
    ranks = np.exp(base[:, 1:]).copy()
    codes = np.char.add(np.char.add(state, "/"), phenotype)
    for label in (0, 1):
        for cell in np.unique(codes[test]):
            sel = codes[test] == cell
            eligible = (codes[cal] == cell) & (labels == label)
            reference = np.sort(score[cal[eligible], label])
            tail = len(reference) - np.searchsorted(reference, score[test[sel], label], side="left")
            ranks[sel, label] = (tail + 32 * ranks[sel, label]) / (len(reference) + 32)
    assert np.all((ranks > 0) & (ranks <= 1))
    return np.c_[np.ones(len(test)), np.log(ranks)]


def forecast(tag, ids, y, states, phenotype):
    file = ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz"
    pos = pd.Index(ids)
    with np.load(file) as g, np.load(PRIOR / f"{tag}.npz") as a, np.load(PRIOR / f"{tag}_reversed.npz") as b:
        q, t = g["q"], g["train"]
        z = np.full((len(ids), g["coords"].shape[1]), np.nan)
        z[np.r_[t, q]] = g["coords"]
        for left, right in (("calibration", "readout"), ("readout", "calibration"), ("donors", "donors")):
            np.testing.assert_array_equal(a[left], b[right])
        for rec in (a, b):
            np.testing.assert_array_equal(rec["ids"], ids[q])
            assert rec["geometry"].item() == sha256(file)
        donor, cal, fit = (pos.get_indexer(a[k]) for k in ("donors", "calibration", "readout"))
        assert min(np.r_[donor, cal, fit]) >= 0
        ask = np.r_[cal, fit, q]
        s, offset = spacing(z, donor, y, ask)
        state = states[ask]
        raw = phenotype[ask]
        shuffled = raw.copy()
        c = np.arange(len(cal))
        f = np.arange(len(cal), len(cal) + len(fit))
        test = np.arange(len(cal) + len(fit), len(ask))
        rng = np.random.default_rng(441)
        for block in (c, f, test):
            for name in np.unique(state[block]):
                loc = block[state[block] == name]
                shuffled[loc] = rng.permutation(raw[loc])
        arms = []
        for ci, fi, source in ((c, f, a), (f, c, b)):
            ii = np.r_[fi, test]
            labels = y[ask[ci]]
            base = rank_features(s[ci], s[ii], labels, state[ci], state[ii])
            xs = [base, *[conditional(s, ci, ii, labels, state, cohort, base) for cohort in (raw, shuffled)]]
            p = [readout(x, offset[ii], y[ask[fi]], len(fi)) for x in xs]
            np.testing.assert_allclose(p[0], source["real"], atol=1e-8, rtol=1e-7)
            arms.append(p)
    result = mean_odds(*np.array(arms))
    np.savez_compressed(OUT / f"{tag}.npz", q=q, ids=ids[q], p=result, directions=arms, source=sha256(file))
    return q, result


def main():
    ids, y, best, known, later = load_booking_conformity()
    personal = ["RoomService", "Spa", "VRDeck"]
    retail = ["FoodCourt", "ShoppingMall"]
    df = pd.concat(
        [
            pd.read_csv(
                ROOT / f"data/raw/{s}.csv",
                usecols=["PassengerId", "HomePlanet", "CryoSleep", *personal, *retail],
            )
            for s in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(df.PassengerId, ids)
    state = (
        df.HomePlanet.fillna("?") + "/" + df.CryoSleep.map({True: "S", False: "A"}).fillna("?")
    ).to_numpy(str)
    phenotype = (2 * df[personal].gt(0).any(axis=1) + df[retail].gt(0).any(axis=1)).to_numpy(int).astype(str)
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    n = len(y)
    oof = np.full((4, n), np.nan)
    report = dict(
        reference=59376537,
        folds={},
        method="Estimate the class-conditional upper-tail rank of the scored eighth-donor spacing within observed positive retail/personal spending patterns, original planet and sleep state. Use 32 pseudo-observations distributed according to the original parent rank. Refit the same readout in both directions. Control permutes the four receipt patterns within each planet/sleep cell separately for each booking role and query set. Transfer one quarter of the conditional versus scored true-calibration readout difference.",
        gate="Require positive five-fold transfer, improvement against the shuffled-phenotype transfer and native improvement, with a nonnegative late fold or three positive folds.",
    )
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        q, (base, new, displaced) = forecast(tag, ids, y, state, phenotype)
        score = replay(best[q], base, new, 0.25, 1e-7)
        control = replay(best[q], base, displaced, 0.25, 1e-7)
        if k == "full":
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            report["changed_on_test"] = int(((score >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(
                ids[q],
                best[q],
                base,
                new,
                score,
                report,
                version="rank_first_receipt_conditioned_ranks",
                weight=0.25,
            )
            return
        oof[:, q] = [score, control, base, new]
        report["folds"][k] = comparison(y[q], best[q], score)
        if k == 3:
            np.testing.assert_array_equal(np.isfinite(oof[0]), known)
            report["all"] = comparison(y[known], best[:n][known], oof[0, known])
            report["control"] = comparison(y[known], oof[1, known], oof[0, known])
            report["native"] = comparison(y[known], oof[2, known], oof[3, known])
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            gains = [report[s]["net"] for s in ("all", "control", "native")]
            ok = min(gains) > 0 and (
                report["later"]["net"] >= 0 or sum(r["net"] > 0 for r in report["folds"].values()) >= 3
            )
            report["status"] = "eligible" if ok else "retired"
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(report["status"], gains, report["later"]["net"])
            if not ok:
                return


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
