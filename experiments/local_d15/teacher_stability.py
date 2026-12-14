"""Separate inner partition variance from the amount of data available to recalibration."""

import json
from unittest.mock import patch
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from experiments.local_d15 import curve as cv
from experiments.local_d15.inner_size import paired, trees

SEEDS = (20261214, 20261215, 20261216)


def repeat(x, g, y, t):
    # Keep the tree parameters and training fraction fixed.
    def one(seed):
        def splitter(n_splits, *, shuffle, random_state):
            assert n_splits == 3 and shuffle and random_state == SEEDS[0]
            return GroupKFold(3, shuffle=True, random_state=seed)

        with patch.object(trees, "GroupKFold", splitter):
            return trees.inner_teacher(x, g, y, t)

    return np.mean([one(seed) for seed in SEEDS], axis=0)


def refine(g, n, six):
    names, idx = np.unique(g[:n], return_inverse=True)
    fold = (np.random.default_rng(cv.SEED).permutation(len(names)) % 12)[idx]
    cv.equal(fold % 6, six)
    for k in range(12):
        assert np.all((fold != k)[six != k % 6])
        assert not np.intersect1d(g[:n][fold == k], g[:n][fold != k]).size
    return fold


def run():
    x, y, g, ids, base = cv.at.inputs()
    n = len(y)
    six = cv.folds(g, n)
    twelve = refine(g, n, six)
    assert cv.replay.booking3_eval.inner_teacher is trees.inner_teacher
    path = cv.OUT / "replay.npz"
    assert cv.b.sha256(path) == json.loads((cv.REPORT / "sixfold.json").read_text())["sha256"]
    earlier = cv.b.output_dir(False, False, seed=cv.SEED) / "replay.npz"
    with np.load(earlier) as a, np.load(path) as b:
        bases, prices = b["bases"], b["price"]
        for data, fold in ((a, six % 3), (b, six)):
            cv.equal(data["ids"], ids[:n])
            cv.equal(data["fold"], fold)
        original = [{name: data[name] for name in cv.replay.CHECKPOINTS} for data in (a, b)]
        expected = [base[cv.up.PANELS.index("new")], b["upward_prices"]]
    zero = cv.at.profiles(x, g)[0][:n] == 4
    hard = np.all((np.vstack([base, expected[1]]) >= 0.5) != y, axis=0)
    stable = np.all((np.vstack([base, expected[1]]) >= 0.5) == y, axis=0)
    assert hard.sum() == 896 and stable.sum() == 7013
    parts = []
    records = {}
    for tag, j, fold in (("repeat3", 0, six % 3), ("repeat6", 1, six), ("more_orders", 1, twelve)):
        print(tag, flush=True)
        before = original[j].copy()
        before["upward_prices"] = cv.upgrade(before, bases[j], prices[j])
        np.testing.assert_allclose(before["upward_prices"], expected[j], atol=1e-10, rtol=0)
        if tag == "more_orders":
            pred = cv.replay.crossfit(x, y, g, ids, fold, bases[j])
        else:
            with patch.object(cv.replay.booking3_eval, "inner_teacher", repeat):
                pred = cv.replay.crossfit(x, y, g, ids, fold, bases[j])
        assert cv.replay.booking3_eval.inner_teacher is trees.inner_teacher
        for k in ("global_pair", "blend", "ranked"):
            cv.equal(before[k], pred[k])
        pred["upward_prices"] = cv.upgrade(pred, bases[j], prices[j])
        p, r = before["upward_prices"], pred["upward_prices"]
        parts.append((p, r[None]))
        detail = paired(y, slice(None), p, r)
        folds = [paired(y, fold == k, p, r) for k in np.unique(fold)]
        for s in ("before", "after", "fixed", "harmed", "net"):
            assert sum(z[s] for z in folds) == detail[s]
        records[tag] = dict(
            all=detail,
            earth_zero=paired(y, zero, p, r),
            fixed_common_wrong=int(((r[hard] >= 0.5) == y[hard]).sum()),
            lost_common_right=int(((r[stable] >= 0.5) != y[stable]).sum()),
            by_stage={k: paired(y, slice(None), before[k], pred[k]) for k in list(pred)[3:-1]},
            by_fold=folds,
        )
        print(tag, detail, flush=True)
    score = cv.up.sleep_propensity.assess
    average, ok = score(y, g, parts[:2], ["repeat"])
    size, _ = score(y, g, parts[2:], ["more_orders"])
    advance = ok and all(
        records[k]["all"][m] > 0 for k in ("repeat3", "repeat6") for m in ("net", "log_gain")
    )
    report = dict(
        protocol="b2dd289c",
        seeds=SEEDS,
        results=records,
        order=["mean", "lower", "upper"],
        intervals=average | size,
        advance=advance,
        limits="The last arm changes the outer fold count for recalibration only. No extra labels would be available in a deployment fit. All arms reuse development outcomes.",
    )
    (cv.REPORT / "teacher_stability.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
