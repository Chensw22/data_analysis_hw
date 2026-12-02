"""Check for recurring cabin effects using disjoint base-fit, calibration and evaluation orders."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import expit, logit
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from rebuild_reserved_order_models_d02 import source_fields
from scored_missing_receipts_d01 import load

ROOT = Path(__file__).resolve().parent
PERIODS = np.arange(2, 65)


def phases(position):
    angle = 2 * np.pi * position[:, None] / PERIODS
    return np.stack([np.cos(angle), np.sin(angle)], axis=2)


def matched_shuffle(cabin):
    observed = cabin.dropna().drop_duplicates().copy()
    observed["block"] = observed.number // 128
    rng = np.random.default_rng(482041)
    observed["sham"] = observed.groupby(["deck", "side", "block"]).number.transform(rng.permutation)
    return cabin.merge(observed.drop(columns="block"), how="left", sort=False).sham.to_numpy()


def corrections(waves, zone, probability, labels, calibrate, query):
    # Select a period and both phase coefficients on calibration orders only.
    # Coefficients are ridge-shrunk Newton updates to the base log odds.
    offset = np.zeros(len(query))
    for key in np.unique(zone[calibrate]):
        rows = calibrate[(zone[calibrate] == key) & np.isfinite(waves[calibrate, 0, 0])]
        selected = (zone[query] == key) & np.isfinite(waves[query, 0, 0])
        if len(rows) < 100 or not selected.any():
            continue
        z = waves[rows]
        p = probability[rows]
        grad = np.einsum("n,npi->pi", labels[rows] - p, z)
        hessian = np.einsum("n,npi,npj->pij", p * (1-p), z, z)
        coef = np.linalg.solve(hessian + 16 * np.eye(2), grad[..., None])[..., 0]
        peak = np.argmax((grad * coef).sum(axis=1))
        offset[selected] = waves[query[selected], peak] @ coef[peak]
    return expit(logit(probability[query]) + offset)


def main():
    train, test = [pd.read_csv(ROOT / "data/official" / f"{part}.csv").drop(columns="Name")
                   for part in ("train", "test")]
    target = train.pop("Transported").to_numpy(bool)
    frame = pd.concat([train, test], ignore_index=True)
    group = frame.PassengerId.str[:4].to_numpy()
    fields, categories, *_ = source_fields(frame)
    cabin = frame.Cabin.str.extract(r"(?P<deck>[^/]+)/(?P<number>\d+)/(?P<side>[^/]+)")
    cabin["number"] = pd.to_numeric(cabin.number)
    zone = (cabin.deck.fillna("?") + "/" + cabin.side.fillna("?") + "/" +
            frame.CryoSleep.astype("string").fillna("?")).to_numpy(str)
    real = phases(cabin.number.to_numpy())
    sham = phases(matched_shuffle(cabin))
    n = len(target)
    group_folds = GroupKFold(4, shuffle=True, random_state=592631)
    folds = list(group_folds.split(train, groups=group[:n]))
    predictions = np.empty((len(frame), 3))
    for number, (fit, query) in enumerate([*folds, (np.arange(n), np.arange(n, len(frame)))]):
        answers = []
        halves = GroupKFold(2, shuffle=True, random_state=14981 + number)
        for a, b in halves.split(fit, groups=group[fit]):
            base, calibration = fit[a], fit[b]
            assert not np.isin(group[base], group[calibration]).any()
            assert not np.isin(group[fit], group[query]).any()
            model = CatBoostClassifier(iterations=600, depth=6, learning_rate=.048,
                                       l2_leaf_reg=7, cat_features=categories, verbose=False,
                                       allow_writing_files=False, thread_count=3, random_seed=14981)
            model.fit(fields.iloc[base], target[base])
            prob = np.full(len(frame), np.nan)
            active = np.r_[calibration, query]
            prob[active] = model.predict_proba(fields.iloc[active], thread_count=3)[:, 1]
            answers.append(np.column_stack([prob[query], *[
                corrections(w, zone, prob, target, calibration, query) for w in (real, sham)]]))
        predictions[query] = np.mean(answers, axis=0)
        print("Completed split", number, flush=True)
    ids, labels, incumbent, comparable, late, common, persistent, _ = load()
    np.testing.assert_array_equal(frame.PassengerId, ids)
    np.testing.assert_array_equal(labels, target)
    classes = predictions >= .5
    base, candidate, control = classes.T
    revision = (base == incumbent) & (candidate != base) & (control == base)
    report = {"arms": ["base", "actual_period", "shuffled_period"],
              "periods": [2, 64], "selection": "One period per deck/side/sleep stratum with at least 100 calibration passengers.",
              "validation": "Four held-out booking folds. Within each fit, each half calibrates predictions from a tree fit on the other half. Both predictions are averaged.",
              "comparable_public_parent": 59199611,
              "accuracy": (classes[:n] == target[:, None]).mean(0).tolist(),
              "log_loss": [log_loss(target, p) for p in predictions[:n].T],
              "per_fold_correct": [(classes[q] == target[q, None]).sum(0).tolist() for _, q in folds],
              "standalone_test_differences_from_parent": (classes[n:] != incumbent[n:, None]).sum(0).tolist(),
              "control_excluded_test_changes": int(revision[n:].sum()), "paired": {}}
    for name, mask in {"all_comparable": comparable, "previously_used_late": late,
                       "common": comparable & common[:n], "persistent": comparable & persistent[:n]}.items():
        edits = revision[:n] & mask
        report["paired"][name] = {"fixed": int((edits & (incumbent[:n] != target)).sum()),
                                  "harmed": int((edits & (incumbent[:n] == target)).sum())}
    path = ROOT / "reports/rank_first/berth_periodicity.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(ROOT / "artifacts/berth_periodicity.npz", ids=ids, probabilities=predictions)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
