"""Retrospective coverage only. Neither votes nor correctness masks are training inputs."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import scale_mix as sm, state_variance as sv, stage_calibration as sc
from experiments.local_d15.stage_calibration import cv, tw


def run():
    x, y, g, ids = cv.b.load_manifest()
    n = len(y)
    f, final, _, hashes = sc.inputs(y, g, ids)
    prev = json.loads((cv.REPORT / "scale_mix.json").read_text())
    with np.load(tw.OUT / "replay.npz") as z:
        groups = sm.vote_groups(z, y, g, ids, f)
        assert sm.agreement(z, y, g, ids, f) == prev["retrospective"]
    grid = np.vstack(list(groups.values()))
    assert grid.shape == (26, n)
    yes = np.nanmin(grid, axis=0) >= 0.5
    no = np.nanmax(grid, axis=0) < 0.5
    missed = (yes & ~y.astype(bool)) | (no & y.astype(bool))
    cv.equal(missed.sum(), n - prev["retrospective"]["correct_upper_bound"])
    p = final[1:].mean(0)
    cell = cv.at.profiles(x, g)[0][:n]
    pay, _, arrays = sv.lin.design(x, g, ids)
    idx = pay[pay < n]
    assert len(idx) == 3200
    counts = sv.forecast(idx, arrays, f % 6, y, g), sv.forecast(idx, arrays, f, y, g)
    a, b, _ = np.mean(counts, axis=0)
    cv.equal(missed[idx].sum(), 197)
    assert (b >= a).all()
    rescue = np.zeros(n, bool)
    rescue[idx] = missed[idx] & np.where(y[idx], b >= 0.5, a < 0.5)
    cv.equal(rescue.sum(), 150)
    extra = np.full((2, n), np.nan)
    extra[:, idx] = np.stack([a, b])
    enlarged = np.vstack([grid, extra])
    cv.equal(np.any((np.isfinite(enlarged) & ((enlarged >= 0.5) == y)), axis=0), ~missed | rescue)
    zero = cell == 4
    cv.equal([zero.sum(), yes[zero].sum(), y[yes & zero].sum(), missed[zero].sum()], [1777, 1067, 819, 299])
    means = (final[1:] >= 0.5) != y
    limit = n - int(np.ceil(0.98 * n))
    margin = [0.1, 0.2, 0.3, 0.4]
    avg_wrong = (p >= 0.5) != y
    cv.equal((~avg_wrong).sum(), 7500)

    def stat(mask):
        hard = missed & mask
        return dict(
            n=int(mask.sum()),
            orders=int(np.unique(g[:n][mask]).size),
            wrong=means[:, mask].sum(1).tolist(),
            both=int(means[:, mask].all(0).sum()),
            unanimous_wrong=int(hard.sum()),
            wrong_no=int((no & hard).sum()),
            wrong_yes=int((yes & hard).sum()),
            all_yes=int(yes[mask].sum()),
            true_yes=int(y[yes & mask].sum()),
            estimated_yes=round(float(p[yes & mask].sum()), 3),
            endpoints_help=int(rescue[mask].sum()),
            left=int((hard & ~rescue).sum()),
            minimum_new_correct=max(0, int((hard & ~rescue).sum()) - limit),
            margin_counts=[int((hard & (abs(p - 0.5) >= m)).sum()) for m in margin],
            avg_errors_by_margin=[int((avg_wrong & mask & (abs(p - 0.5) >= m)).sum()) for m in margin],
        )

    group = {
        "earth_zero": zero,
        "other_zero": cell == 5,
        "full_earth_mars": np.isin(np.arange(n), idx),
        "other_bills": (cell < 3) & ~np.isin(np.arange(n), idx),
        "europa_or_unknown_paid": cell == 3,
    }
    cv.equal(np.sum(list(group.values()), axis=0), 1)
    summary = {k: stat(v) for k, v in group.items()}
    main = stat(np.ones(n, bool))
    cv.equal(sum(r["left"] for r in summary.values()), main["left"])
    other = (cell != 4) & ~group["full_earth_mars"]
    rest = means[:, other].sum(1)
    report = dict(
        sources=hashes,
        original=prev["protocol"],
        max_errors=limit,
        margin_thresholds=margin,
        all=main,
        necessary_beyond_margin=np.maximum(0, np.array(main["avg_errors_by_margin"]) - limit).tolist(),
        groups=summary,
        endpoint_oracle_correct=n - main["left"],
        perfect_4977_else_unchanged=(n - rest).tolist(),
        minimum_extra_outside_4977=np.maximum(0, rest - limit).tolist(),
        limits="Retrospective only. Endpoints are the low and high model probabilities averaged across two partitions, with the gate allowed to vary arbitrarily. Only the archived decisions and these endpoints are bounded. New predictors can differ.",
    )
    print(report["necessary_beyond_margin"], report["perfect_4977_else_unchanged"], main)
    (cv.REPORT / "unanimous_budget.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
