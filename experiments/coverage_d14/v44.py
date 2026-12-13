"""Reproduce the deployed v44 vote, then fit that recipe on eight booking folds.

Run from the project root with .venv/bin/python -B -m experiments.coverage_d14.v44
2026-12-13 full fit vs proposal_batch_v44 on 4,277 rows: max and mean absolute
probability error 0, zero changed decisions at 0.5.
"""
from pathlib import Path
import time

import numpy as np
import pandas as pd

import iterate
import seed_ensemble
from full_roster_booking_validation_n23 import data


ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
ORIGINAL = ART / "proposal_batch_v44"
OUT = ART / "coverage_d14/v44"
SEED = 20261112


def fit(matrices, t, labels, q):
    p = seed_ensemble.fit("v44_seed_ensemble", matrices, t, labels.astype(int), q, SEED)[0]
    assert p.shape == q.shape and ((0 <= p) & (p <= 1)).all()
    return p


def main():
    started = time.monotonic()
    iterate.assert_frozen(ART / "run_019")
    assert iterate.SEEDS[0] == SEED
    train, test, matrices, _ = iterate.dataset()
    raw, y, groups, fold = data()
    np.testing.assert_array_equal(train.PassengerId, raw.PassengerId)
    np.testing.assert_array_equal(train.Transported, y)
    with np.load(ART / "nov25_production_anchor_cpu/oof.npz") as old:
        np.testing.assert_array_equal(old["fold"], fold)
        np.testing.assert_array_equal(old["passenger"], raw.PassengerId)

    history = pd.read_csv(ORIGINAL / "test_probabilities.csv", converters={"probability": float})
    submitted = pd.read_csv(ORIGINAL / "submission.csv")
    np.testing.assert_array_equal(history.PassengerId, test.PassengerId)
    np.testing.assert_array_equal(submitted.PassengerId, test.PassengerId)
    expected = history.probability.to_numpy()
    np.testing.assert_array_equal(expected >= .5, submitted.Transported)
    full = fit(matrices, np.arange(len(y)), y, np.arange(len(y), len(y) + len(test)))
    error = np.abs(full - expected)
    changes = np.count_nonzero((full >= .5) != submitted.Transported.to_numpy())
    print(f"v44 seed={SEED} test={len(full)} max_abs={error.max():.17g} "
          f"mean_abs={error.mean():.17g} changed={changes} seconds={time.monotonic()-started:.1f}",
          flush=True)
    np.testing.assert_allclose(full, expected, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(full >= .5, submitted.Transported)

    OUT.mkdir(parents=True, exist_ok=True)
    covered = np.zeros(len(y), dtype=int)
    for k in range(8):
        t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        assert len(q) and not np.intersect1d(groups[t], groups[q]).size
        p = fit(matrices, t, y[t], q)
        np.savez_compressed(OUT / f"fold{k}.npz", t=t, q=q, training_labels=y[t], p=p)
        covered[q] += 1
        print(f"fold={k} train={len(t)} query={len(q)} elapsed={time.monotonic()-started:.1f}s",
              flush=True)
    assert (covered == 1).all()


if __name__ == "__main__":
    main()
