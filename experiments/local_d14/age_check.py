"""Falsification test for an age-period pattern found during exploratory screening."""

import json

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.earth_d14.worker import load_manifest, split
from experiments.fmixed_d14.run import inner_teacher
from experiments.local_d14.complete import CACHE, stats
from experiments.local_d14.small_charges import deltas
from experiments.roster_cells_d14.worker import profiles
from experiments.local_d14.evaluate import ART, REPORT, odds, compare
from experiments.receipt_index_directions_d05.run import teacher
from experiments.solo_zones_d14.affinity import inputs
from experiments.zone_d14.assess import paired

PERIODS = (*range(3, 13), 20)


def moments(x, y, g, ids, age):
    design = np.c_[inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)]
    blocks = {}
    for name, count in (("fresh", 4), ("alt", 5), ("fold", 5), ("full", 1)):
        blocks[name] = []
        for k in range(count):
            tag = "full" if name == "full" else name + str(k)
            t, q = split(tag)
            assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
            if name == "fresh":
                p = inner_teacher(design, g, y, t)[t]
            else:
                p = teacher(tag, ids, t, q)[0][: len(t)]
                folder = (
                    "independent_booking_partition_d05" if name == "alt" else "tabicl_support_prevalence_d04"
                )
                src = f"fold{k}.npz" if name == "alt" else f"{tag}_teacher.npz"
                with np.load(ART / folder / src) as z:
                    inner = z["inner"]
                    for a in np.unique(inner):
                        assert not np.intersect1d(g[t[inner == a]], g[t[inner != a]]).size
            residual = np.bincount(age[t], weights=y[t] - p, minlength=81)
            curvature = np.bincount(age[t], weights=p * (1 - p), minlength=81)
            blocks[name].append((q, residual, curvature))
    return blocks


def codes(period, rng=None):
    slots = range(80 // period + 1)
    index = (
        np.arange(81) % period
        if rng is None
        else np.concatenate([rng.permutation(period) for _ in slots])[:81]
    )
    z = np.eye(period)[index] - 1 / period
    z[80] = 0.0
    return z


def compute(z, blocks, age, n):
    shift = np.full(n, np.nan)
    for q, res, w in blocks:
        beta = np.linalg.solve((z.T * w) @ z + 100 * np.eye(z.shape[1]), z.T @ res)
        assert np.isnan(shift[q]).all()
        shift[q] = (z @ beta)[age[q]]
    return shift


def run():
    x, y, g, ids = load_manifest()
    assert x.Age.dropna().between(0, 79).all()
    age = x.Age.fillna(80).to_numpy(int)
    n = len(y)
    with np.load(CACHE / "predictions.npz") as f:
        np.testing.assert_array_equal(f["ids"], ids)
        np.testing.assert_array_equal(f["y"], y)
        base = f["control_paid_pool"]
    with np.load(ART / "local_d14/reference.npz") as f:
        np.testing.assert_array_equal(f["ids"], ids)
        old = f["primary"]
        known = f["known"]
    blocks = moments(x, y, g, ids, age)

    def shifts(z):
        a = compute(z, blocks["fresh"], age, n)
        b = compute(z, blocks["alt"], age, n)
        assert np.isfinite([a, b]).all()
        return dict(fresh=a, alt=b, mean=(a + b) / 2)

    report = dict(
        protocol="Exploratory age modulo grouping. Centered indicators with a ridge Newton step of penalty 100. Missing age gets no adjustment. Fit on training-order inner tree residuals, using different teacher recipes for the two partitions. Historical and full scores use the old tree teacher. Neither teacher is the evaluation anchor. The partitions share passengers.",
        controls="999 permutations of the twelve phases, independently within each consecutive block of twelve ages. Add one for the observed assignment. Comparison is for the selected period only. No adjustment for screening eleven periods or other models.",
        screen={},
        placebo={},
    )
    for j in PERIODS:
        report["screen"][j] = {k: compare(y, base, d, np.arange(n)) for k, d in shifts(codes(j)).items()}
    z = codes(12)
    active = shifts(z)
    test = compute(z, blocks["full"], age, len(ids))[n:]
    masked = compute(z, blocks["fold"], age, n)
    np.testing.assert_array_equal(np.isfinite(masked), known)
    report["historical"] = compare(y, old, masked, np.flatnonzero(known))
    report["historical"]["test_delta"] = int(((odds(old[n:]) + test >= 0) != (old[n:] >= 0.5)).sum())
    report["observed"] = stats(y, g, base, expit(odds(base) + np.r_[active["mean"], test]))
    report["observed"]["orders"] = paired(g, y, base[:n], active["mean"])
    effects, _, _ = deltas(ids, y, g, profiles(x, g)[0])
    report["combination_with_period12"] = {
        key: {
            name: compare(y, base, d + effects[key][name][:n], np.arange(n))
            for name in ["small_half", "constant"]
        }
        for key, d in active.items()
    }
    rng = np.random.default_rng(141214)
    control = {k: [] for k in active}
    eta = odds(base[:n])
    raw = (eta >= 0) == y
    sign = 1 - 2 * y
    loss = np.logaddexp(0, sign * eta).sum()
    for _ in range(999):
        for k, d in shifts(codes(12, rng)).items():
            adjusted = eta + d
            control[k].append(
                (
                    int(((adjusted >= 0) == y).sum() - raw.sum()),
                    round(float(loss - np.logaddexp(0, sign * adjusted).sum()), 3),
                )
            )
    for k, v in control.items():
        actual = report["screen"][12][k]
        comparison = np.asarray(v) >= [actual["net"], actual["log_gain"]]
        report["placebo"][k] = dict(
            zip(("net_at_least", "log_gain_at_least"), ((comparison.sum(0) + 1) / 1000).tolist())
        )
    # A separate screen where only the largest count matters. How often
    # does the same search with scrambled age codes find an equal gain?
    actual = max(r["alt"]["net"] for r in report["screen"].values())
    best = []
    for _ in range(499):
        best.append(
            max(
                int(((eta + compute(codes(j, rng), blocks["alt"], age, n) >= 0) == y).sum() - raw.sum())
                for j in PERIODS
            )
        )
    report["count_only_control"] = dict(
        experiment="Select the largest five-fold accuracy gain among all 11 periods. Repeat the entire search on 499 sets of scrambled codes.",
        correct=int(raw.sum() + actual),
        net=actual,
        matched_or_better=int(np.sum(np.array(best) >= actual)),
        tail=(1 + int(np.sum(np.array(best) >= actual))) / 500,
    )
    print(report["observed"], report["historical"], report["placebo"], report["count_only_control"])
    np.savez_compressed(CACHE / "age_check.npz", ids=ids, y=y, group=g, **active, test=test, masked=masked)
    (REPORT / "age_check.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
