"""Use residuals from other orders excluded by the exact same fitted predictor."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import latent_ages as la
from experiments.local_d15.linear_location import cv, panels

NAMES = ("mixture", "position", "exact", "chain_one", "chain_two")


def leave_order(assignment, fold, g, y, ref):
    i, draws, seat, exact = assignment
    keys = np.vstack((draws, seat, exact))
    out = np.tile(ref, (len(NAMES), 1))
    available = []
    for j, row in enumerate(i):
        eligible = (fold[i] == fold[row]) & (seat == seat[j]) & (g[i] != g[row])
        if not eligible.any():
            continue
        donors = i[eligible]
        assert row not in donors and not (g[donors] == g[row]).any()
        match = keys[:, eligible] == keys[:, j, None]
        available.append(match[:-2].sum(1).mean())
        p = ref[donors]
        step = (match @ (y[donors] - p)) / (4 + match @ (p * (1 - p)))
        z = expit(logit(ref[row]) + step)
        halves = z[:-2].reshape(2, la.DRAWS).mean(1)
        out[:, row] = np.r_[halves.mean(), z[-2:], halves]
    return out, dict(any_position=len(available), mean_support=float(sum(available) / len(i)))


def paired(assignment, x, y, g, ids, fine, coarse, reference, old):
    i, draws, _, _ = assignment
    cv.equal(fine % 3, coarse)
    out = np.tile(reference, (2, 1))
    out[:, i] = np.nan
    counts = []
    for k, (t, q, teacher) in enumerate(la.signed_tariff.teachers("new", x, y, g, ids, fine)):
        cv.equal(t, np.flatnonzero(fine != k))
        cv.equal(q, np.flatnonzero(fine == k))
        a, b = np.flatnonzero(fine[i] == (k + 3) % 6), np.flatnonzero(fine[i] == k)
        donor = i[a]
        ix = np.searchsorted(t, donor)
        cv.equal(t[ix], donor)
        fit = np.flatnonzero(coarse != k % 3)
        cv.equal(np.sort(np.r_[fit, np.flatnonzero(fine == (k + 3) % 6)]), t)
        assert not np.intersect1d(g[fit], g[np.r_[donor, q]]).size
        assert not np.intersect1d(g[t], g[q]).size
        counts.append(len(a))
        for j, p in enumerate((old[donor], teacher[ix])):
            samp = la.update(draws, a, b, y[donor] - p, p * (1 - p), reference[i[b]])
            out[j, i[b]] = samp.mean(0)
    assert np.isfinite(out).all()
    return out, counts


def evaluate(x, y, g, ids, base, ref, assignment):
    splits = list(panels(y, g, ids, base))
    old = json.loads((cv.REPORT / "combined_neighbors.json").read_text())
    cv.equal([v[0] for v in splits], old["panels"])
    cv.equal(((ref >= 0.5) == y).sum(1), old["correct"][-1])
    parts = []
    support = {}
    for p, (key, f, _) in zip(ref, splits, strict=True):
        out, support[key] = leave_order(assignment, f, g, y, p)
        parts.append((p, out))
    score = cv.up.sleep_propensity.assess
    previous, ok = score(y, g, parts[:-1], NAMES)
    last, _ = score(y, g, parts[-1:], NAMES)
    j = old["panels"].index("new")
    alt, counts = paired(assignment, x, y, g, ids, splits[-1][1], splits[j][1], ref[-1], ref[j])
    comparison, _ = score(y, g, [(ref[-1], alt)], ("nested", "tree"))
    hard = np.stack([((v >= 0.5) != y) for _, v in parts]).all(0)
    before = ((ref >= 0.5) != y).all(0)
    passed = (
        ok
        and hard[0].sum() < before.sum()
        and all(
            last["mixture"][m][0] > 0 and comparison["nested"][m][0] > max(0, comparison["tree"][m][0])
            for m in ("net", "log_gain")
        )
    )
    return dict(
        protocol="ce8caf6d",
        methods=NAMES,
        support=support,
        order=["mean", "lower", "upper"],
        previous=previous,
        sixfold=last,
        nested=comparison,
        calibration_n=counts,
        common=hard.sum(1).tolist(),
        added=(hard & ~before).sum(1).tolist(),
        recovered=(before & ~hard).sum(1).tolist(),
        advance=bool(passed),
        limits="Each query excludes its booking from training and calibration. Calibration sets overlap across queries. Intervals resample fixed predictions.",
    )


def run():
    x, y, g, ids, base = cv.at.inputs()
    boards, active, groups, names, n = la.visible()
    cv.equal(groups, g)
    cv.equal(names, ids)
    cv.equal(n, len(y))
    assignment = la.assignments(boards, active, n)
    ref = la.cn.combine(x, y, g, ids, base)[0][-1]
    report = evaluate(x, y, g, ids, base, ref, assignment)
    print(report["common"], report["advance"])
    (cv.REPORT / "age_calibration.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
