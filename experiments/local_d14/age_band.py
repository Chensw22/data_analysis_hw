"""Estimate one child age interval from residuals within the training bookings."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.earth_d14.worker import load_manifest
from experiments.local_d14.complete import CACHE, stats
from experiments.local_d14.itinerary import training
from experiments.local_d14.evaluate import ART, REPORT, ROOT, odds, compare, sha256
from experiments.local_d14.shortlist import archive
from experiments.local_d14.small_charges import export
from experiments.roster_cells_d14.worker import profiles
from experiments.zone_d14.assess import paired
from online_iteration_d11 import freeze
from scored_neighborhood_incumbent import proxy, adjustments

SOURCE = CACHE / "itinerary.npz"
OLD = ART / "local_d14/reference.npz"


def age_codes(x, g):
    cell = profiles(x, g)[0]
    # The first observed positive charge is at age 13. Missing ages and
    # everyone outside the selected population share the inactive code 13.
    assert x.Age[cell < 4].min() == 13
    ages = x.Age.fillna(80).to_numpy()
    assert (ages == ages.astype(int)).all()
    return np.where((cell == 4) & (ages < 13), ages, 13).astype(int)


def moments(x, y, g, age):
    panels = {}
    for name, t, q, h in training(x, y, g):
        assert np.all((h[t] > 0) & (h[t] < 1))
        grad = np.bincount(age[t], weights=y[t] - h[t], minlength=14)[:13]
        curvature = np.bincount(age[t], weights=h[t] * (1 - h[t]), minlength=14)[:13]
        panels.setdefault(name, []).append((q, grad, curvature))
    return panels


def intervals(width=3):
    left, right = np.triu_indices(13, k=width - 1)
    return ((left[:, None] <= np.arange(13)) & (right[:, None] >= np.arange(13))).astype(float)


def coefficients(grid, residual, weight, ridge):
    gradient = grid @ residual
    step = gradient / (grid @ weight + ridge)
    best = (gradient * step).argmax(axis=-1)
    return best, step


def score_shift(panel, age, grid, ridge):
    pred = np.full(len(age), np.nan)
    chosen = []
    for q, res, w in panel:
        k, b = coefficients(grid, res, w, ridge)
        use = np.flatnonzero(grid[k])
        chosen.append([int(use.min()), int(use.max()), float(b[k])])
        assert np.isnan(pred[q]).all()
        pred[q] = np.r_[grid[k] * b[k], 0.0][age[q]]
    return pred, chosen


def shifts(panels, age, n, grid, ridge):
    parts = {}
    windows = {}
    for name, panel in panels.items():
        parts[name], windows[name] = score_shift(panel, age, grid, ridge)
    fresh, alt = parts["fresh"][:n], parts["alt"][:n]
    return (
        dict(mixed=(fresh + alt) / 2, aligned=fresh, legacy=parts["fold"][:n], alternate=alt),
        parts["full"][n:],
        windows,
    )


def reorder(panels, age, y, refs):
    # For each permutation, reorder whole age levels identically across all
    # outer folds and optimize a new interval separately within each fold.
    rng = np.random.default_rng(20261214)
    permutations = np.vstack([np.arange(13), rng.random((1999, 13)).argsort(axis=1)])
    ix = np.flatnonzero(age[: len(y)] < 13)
    grid = intervals()
    results = {"aligned": [], "mixed": []}
    for perm in np.array_split(permutations, 20):
        candidates = grid[:, perm].transpose(1, 0, 2)
        adjust = {}
        for key in ("fresh", "alt"):
            v = np.full((len(perm), len(ix)), np.nan)
            for q, res, w in panels[key]:
                k, b = coefficients(candidates, res, w, 16)
                idx = np.arange(len(perm)), k
                keep = np.isin(ix, q)
                v[:, keep] = b[idx][:, None] * candidates[idx][:, age[ix[keep]]]
            assert np.isfinite(v).all()
            adjust[key] = v
        for name, d in dict(aligned=adjust["fresh"], mixed=(adjust["fresh"] + adjust["alt"]) / 2).items():
            ref = odds(refs[name][ix])
            sign = np.where(y[ix], -1, 1)
            diff = np.sum((ref + d >= 0) == y[ix], axis=1) - np.sum((ref >= 0) == y[ix])
            ll = np.logaddexp(0, sign * ref).sum() - np.logaddexp(0, sign * (ref + d)).sum(1)
            results[name].append(np.c_[diff, np.round(ll, 3)])
    return {k: np.vstack(v) for k, v in results.items()}


def backup(ids, old, d, results):
    before = old >= 0.5
    after = odds(old) + d >= 0
    flip = after != before
    prior = archive(ids)
    seen = np.zeros(len(ids), bool)
    for file in (ART / "local_d14/shortlist").glob("*.csv"):
        frame = pd.read_csv(file)
        np.testing.assert_array_equal(frame.PassengerId, ids)
        prior[sha256(file)] = frame.Transported.to_numpy()
        seen |= frame.Transported.to_numpy() != before
    assert seen.sum() == 150
    result = dict(
        changed=int(flip.sum()),
        outside_shortlist=int((flip & ~seen).sum()),
        nearest_prior=min(int((after != p).sum()) for p in prior.values()),
    )
    assert result["nearest_prior"] > 0
    if all(v["net"] > 0 and v["log_gain"] > 0 for v in results.values()):
        evidence = dict(
            reference="59789584",
            exploratory=True,
            scheduled=False,
            method="Add one fitted log-odds shift for a contiguous interval of child ages among unbilled Earth passengers. Select interval using inner out-of-booking tree residuals, minimum width three, ridge penalty 16.",
            validation={
                k: {name: v[name] for name in ("fixed", "harmed", "net", "log_gain")}
                for k, v in results.items()
            },
            sources={str(OLD.relative_to(ROOT)): sha256(OLD)},
            details="reports/local_d14/age_band.json",
        )
        packet = dict(
            parent=old, ids=ids, old=np.full(len(ids), 0.5), new=expit(d), weight=1.0, recipe="increment"
        )
        name = freeze("age_band", packet, evidence, batch="d14")
        np.testing.assert_array_equal(pd.read_csv(ART / name / "submission.csv").Transported, after)
        result["proposal"] = name
    return result


def run():
    x, y, g, ids = load_manifest()
    n = len(y)
    with np.load(SOURCE) as z, np.load(OLD) as h:
        for k, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(v, z[k])
            np.testing.assert_array_equal(v, h[k])
        p, a, old = z["chosen"], z["aligned"], h["primary"]
    ii, truth, prior, known, _ = proxy(True)
    np.testing.assert_array_equal(ii, ids)
    np.testing.assert_array_equal(truth, y)
    alt = expit(odds(prior) + adjustments(ids, prior, True))
    np.testing.assert_array_equal(np.isfinite(alt[:n]), known)
    refs = dict(mixed=p, aligned=a, legacy=old, alternate=alt)
    age = age_codes(x, g)
    panels = moments(x, y, g, age)
    delta, full, windows = shifts(panels, age, n, intervals(), 16)
    report = dict(
        protocol="Earth with no reported positive charge. Ages 0 through 12 precede the first observed payer. For each outer training set fit three inner booking folds of CatBoost. Maximize squared total residual divided by curvature plus 16 over the 66 intervals of width at least three. Apply a single ridge Newton step to queries inside that interval. Use the same teacher recipe in every fold and the full fit.",
        limits="Exploratory age and population choice after prior residual analyses. The split variants share labels. Legacy predictions omit 161 and have a historical calibration dependency. The order bootstrap holds fitted models fixed. The age reordering reselects the window, but does not cover all model or subgroup choices.",
        intervals_and_coefficients=windows,
        results={},
        sensitivity={},
    )
    out = {}
    for key, b in refs.items():
        d = delta[key]
        valid = np.isfinite(b[:n])
        np.testing.assert_array_equal(np.isfinite(d), valid)
        stat = compare(y, b, d, np.flatnonzero(valid))
        stat["orders"] = paired(g, y, b[:n], d)
        stat["eligible"] = int((valid & (d != 0)).sum())
        if key in ("mixed", "aligned"):
            out[key] = expit(odds(b) + np.r_[d, full])
            stat.update(stats(y, g, b, out[key]))
        report["results"][key] = stat
        print(key, stat, flush=True)
    for k, grid, penalty in [
        ("penalty8", intervals(), 8),
        ("penalty32", intervals(), 32),
        ("width1", intervals(1), 16),
        ("width5", intervals(5), 16),
        ("all", np.ones((1, 13)), 16),
        *[
            (f"fixed{lo}_{hi}", np.isin(np.arange(13), np.arange(lo, hi + 1))[None, :].astype(float), 16)
            for lo, hi in [(4, 11), (5, 11), (6, 11), (5, 12)]
        ],
    ]:
        d, _, _ = shifts(panels, age, n, grid, penalty)
        report["sensitivity"][k] = {
            name: compare(y, b, d[name], np.flatnonzero(np.isfinite(b[:n]))) for name, b in refs.items()
        }
    permutations = reorder(panels, age, y, refs)
    for name, v in permutations.items():
        row = report["results"][name]
        np.testing.assert_allclose(v[0], [row["net"], row["log_gain"]], atol=1e-9, rtol=0)
    ge = [(v >= v[0]) for v in permutations.values()]
    ties = ge[0] & ge[1]
    report["shuffled_age_levels"] = dict(
        draws=1999,
        seed=20261214,
        at_least_observed_in_both=ties[1:].sum(0).tolist(),
        measures=["net", "log_gain_rounded_to_0.001"],
        fractions_with_identity=ties.mean(0).tolist(),
        both_measures_and_both_panels=float(ties.all(1).mean()),
    )
    print(report["shuffled_age_levels"])
    np.testing.assert_allclose(out["mixed"][n:], out["aligned"][n:], atol=1e-12, rtol=0)
    lo, hi, coef = windows["full"][0]
    active = (age >= lo) & (age <= hi)
    np.testing.assert_allclose(full, active[n:] * coef)
    report["full_fit"] = dict(
        rows=int(active[:n].sum()),
        orders=len(np.unique(g[:n][active[:n]])),
        test=int(active[n:].sum()),
        legacy_missing=int((active[:n] & ~np.isfinite(old[:n])).sum()),
    )
    report["test"] = export("age_band", ids[n:], out["mixed"][n:], old[n:] >= 0.5)
    report["on_incumbent"] = backup(ids[n:], old[n:], full, report["results"])
    print(report["full_fit"], report["test"], report["on_incumbent"])
    np.savez_compressed(
        CACHE / "age_band.npz", ids=ids, y=y, group=g, chosen=out["mixed"], aligned=out["aligned"]
    )
    (REPORT / "age_band.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
