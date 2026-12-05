"""Check whether the models rank unanimous errors above similar correct passengers before a vote flips."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.contrastive_booking_metric_d05.coverage import remaining
from experiments.receipt_exception_d05.evaluate import OUT, REPORT, FEES
from scored_context_incumbent import ART, load_booking_conformity


def pairs(frame, eligible, wrong, vote, fold):
    fees = frame[FEES].to_numpy(float)
    # All five amounts and age have independent missing indicators.
    vals = np.c_[np.log1p(fees), frame.Age.to_numpy(float) / 10.0]
    scales = np.nanstd(vals, axis=0).clip(0.1)
    x = np.c_[np.nan_to_num((vals - np.nanmedian(vals, axis=0)) / scales), ~np.isfinite(vals)]
    keys = pd.DataFrame(
        dict(
            vote=vote,
            positive=(fees > 0).sum(axis=1),
            sleep=frame.CryoSleep.fillna("missing"),
            origin=frame.HomePlanet.fillna("missing"),
            fold=fold,
        )
    )
    groups = frame.PassengerId.str[:4].to_numpy()
    out = []
    for positions in keys.groupby(list(keys.columns), sort=False).indices.values():
        a = positions[eligible[positions] & wrong[positions]]
        b = positions[eligible[positions] & ~wrong[positions]]
        if not len(a) or not len(b):
            continue
        cost = cdist(x[a], x[b], "sqeuclidean")
        disallowed = groups[a, None] == groups[b]
        cost[disallowed] = 1e9
        i, j = linear_sum_assignment(cost)
        use = ~disallowed[i, j]
        out.extend(zip(a[i[use]], b[j[use]]))
    a, b = np.asarray(out).T
    assert len(np.unique(a)) == len(a) and len(np.unique(b)) == len(b) and not np.any(groups[a] == groups[b])
    return a, b


def main():
    _, held, vote, eligible = remaining()
    ids, y, best, known, _ = load_booking_conformity()
    np.testing.assert_array_equal(ids[: len(y)][known], held)
    frame = pd.read_csv(ROOT / "data/official/train.csv").loc[known].reset_index(drop=True)
    np.testing.assert_array_equal(frame.PassengerId, held)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        fold = z["folds"][0, : len(y)][known]
    wrong = y[known] != vote
    a, b = pairs(frame, eligible, wrong, vote, fold)
    index = pd.Index(held)
    banks = {"incumbent": best[: len(y)][known]}
    for k in range(5):
        for family, columns in (
            ("tree", ("direct", "receipt", "sleep", "separate")),
            ("conditional", ("conditional", "permuted")),
            ("services", ("direct", "matched", "cycled")),
        ):
            with np.load(OUT / f"fold{k}_{family}.npz") as z:
                pos = index.get_indexer(z["ids"])
                assert np.all(fold[pos] == k) and pos.min() >= 0
                for key in columns:
                    dest = banks.setdefault(f"{family}_{key}", np.full(len(held), np.nan))
                    assert np.isnan(dest[pos]).all()
                    dest[pos] = z[key]
    scores = {key: np.where(vote, -1.0, 1.0) * logit(np.clip(p, 1e-7, 1 - 1e-7)) for key, p in banks.items()}
    for ref, arms in (
        (
            "tree_direct",
            (
                "tree_receipt",
                "tree_sleep",
                "tree_separate",
                "conditional_conditional",
                "conditional_permuted",
            ),
        ),
        ("services_direct", ("services_matched", "services_cycled")),
    ):
        for key in arms:
            scores["increment_" + key] = scores[key] - scores[ref]

    def summary(v, m):
        v = v[m]
        return dict(
            pairs=len(v),
            favored_error=int((v > 0).sum()),
            favored_correct=int((v < 0).sum()),
            ties=int((v == 0).sum()),
            concordance=float(((v > 0).sum() + 0.5 * (v == 0).sum()) / len(v)),
        )

    result = {}
    for key, p in scores.items():
        d = p[a] - p[b]
        assert np.isfinite(d).all()
        result[key] = {
            name: summary(d, m)
            for name, m in (
                ("all", np.ones(len(d), bool)),
                ("previous_false", ~vote[a]),
                ("previous_true", vote[a]),
            )
        }
    dest = OUT / "matched_audit.npz"
    np.savez_compressed(dest, wrong=held[a], correct=held[b])
    population = {}
    for v in (False, True):
        rows = np.flatnonzero(eligible & (vote == v))
        order = rows[np.argsort(-scores["incumbent"][rows], kind="stable")]
        population[str(v)] = [
            dict(passengers=len(part), errors=int(wrong[part].sum()), rate=float(wrong[part].mean()))
            for part in np.array_split(order, 10)
        ]
    report = dict(
        reference=59376537,
        previous_errors=int((eligible & wrong).sum()),
        matched_pairs=len(a),
        population_deciles_highest_exception_risk_first=population,
        method="Retrospective disjoint-passenger minimum-distance matching within previous vote, outer fold, home planet, reported sleep and number of observed positive fees. Match on five log1p amounts, age, and missingness, with different booking IDs per pair. Higher exception score favors the person actually misclassified. Increment subtracts the matched direct model's oriented log odds. No pairs or scores enter model fitting or candidate selection.",
        heads=result,
    )
    (REPORT / "matched.json").write_text(json.dumps(report, indent=2) + "\n")
    print(len(a), {k: round(v["all"]["concordance"], 3) for k, v in result.items()})


if __name__ == "__main__":
    main()
