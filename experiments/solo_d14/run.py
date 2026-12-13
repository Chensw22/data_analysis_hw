"""Solo Earth passengers on G with no observed positive service charge.

Compare unlabeled enrollment composition on opposite sides of the vessel at
the same registration time. Outcomes from neighbors do not enter the features.
Booking-separated logistic fits control broad location and demographics.
"""

from pathlib import Path
import sys
import hashlib
import json
import resource

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from experiments.challenge_d13.readout import setup
from experiments.receipt_index_directions_d05.run import FEES, get_rows
from online_iteration_d11 import odds

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/solo_d14"


def data():
    ids, g, y, actual, matched, views, anchors, _ = setup()
    with np.load(ROOT / "artifacts/local_d14/reference.npz") as z:
        primary = z["primary"]
        for name, v in [("ids", ids), ("group", g), ("y", y), ("known", anchors["fold"][2])]:
            np.testing.assert_array_equal(z[name], v)
    live = np.isfinite(actual)
    np.testing.assert_allclose(primary[live], actual[live], atol=1.0e-12, rtol=0)
    primary[live] = actual[live]
    return ids, g, y, dict(fold=primary, alt=anchors["alt"][1]), matched


def design(ids, g):
    x = pd.concat(
        [
            pd.read_csv(
                ROOT / f"data/official/{part}.csv",
                usecols=["PassengerId", "HomePlanet", "Age", "Cabin", "Destination", "CryoSleep", *FEES],
            )
            for part in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(x.PassengerId, ids)
    size = np.bincount(g)[g]
    age = x.Age.fillna(26.0).to_numpy()
    route = x.Destination.fillna("?").to_numpy()
    sleep = x.CryoSleep.map({True: 1.0, False: 0.0}).fillna(0.5).to_numpy()
    paid = x[FEES].gt(0).any(axis=1).to_numpy()
    deck = x.Cabin.str[:1].eq("G").to_numpy(bool)
    lane = x.Cabin.str[-1].fillna("?").to_numpy()
    star = lane == "S"
    earth = x.HomePlanet.eq("Earth").to_numpy(bool)
    solo = size == 1
    pop = earth & deck & ~paid
    target = pop & solo
    assert int(target.sum()) == 1278
    # Include each nearby Earth booking with unit total mass. Match age
    # within a smooth seven-year scale and emphasize the same destination.
    # Select up to 145 complete bookings in each direction, never self.
    side_valid = earth & (lane != "?")
    grid = np.flatnonzero(pop)
    summaries = []
    selection = []
    for side in (False, True):
        src = np.flatnonzero(side_valid & (star == side))
        order, node, count = np.unique(g[src], return_inverse=True, return_counts=True)
        table = np.argsort(node)
        src = src[table]
        starts = np.r_[0, np.cumsum(count)]
        z = np.column_stack([solo, deck, sleep, paid, solo * deck * (~paid)])
        output = []
        prevalence = []
        # For a second diagnostic, condition on being on G with no charge.
        # Estimate the odds of solo versus party registration separately for
        # confirmed sleepers and other passengers, with a four-cell prior.
        cell = np.eye(4)[solo.astype(int) * 2 + (sleep == 1).astype(int)] * pop[:, None]
        for i in grid:
            idx = np.searchsorted(order, g[i])
            a, b = max(idx - 145, 0), min(idx + 145, len(order))
            rows = src[starts[a] : starts[b]]
            rows = rows[g[rows] != g[i]]
            distance = abs(g[rows] - g[i])
            nrows = np.bincount(g[rows], minlength=g.max() + 1)[g[rows]]
            age_kernel = np.exp(-0.5 * ((age[rows] - age[i]) / 7.0) ** 2)
            alignment = (0.15 + 0.85 * age_kernel) * (0.3 + 0.7 * (route[rows] == route[i]))
            # Compare enrollment composition conditional on this passenger's
            # demographics against the unconditioned composition in this area.
            values = []
            contrasts = []
            for width in (48.0, 180.0):
                w = np.exp(-distance / width) / nrows
                mean = (w @ z[rows]) / w.sum()
                matched = (w * alignment) @ z[rows]
                mass = w @ alignment
                values.extend((matched - mass * mean) / (mass + 8.0))
                values.append(np.log((mass + 8.0) / (w.sum() + 8.0)))
                marginal = w @ cell[rows]
                prior = (marginal + 2.0) / (marginal.sum() + 8.0)
                weights = (w * alignment) @ cell[rows]
                post = (weights + 12.0 * prior) / (weights.sum() + 12.0)
                evidence = np.log(post / prior)
                contrasts.extend(
                    [
                        evidence[3] - evidence[1],
                        evidence[3] - evidence[2],
                        evidence @ [1.0, -1.0, -1.0, 1.0],
                    ]
                )
            output.append(values)
            prevalence.append(contrasts)
        summaries.append(np.array(output))
        selection.append(np.array(prevalence))
    by_side = np.stack(summaries)
    same = by_side[star[grid].astype(int), np.arange(len(grid))]
    opposite = by_side[1 - star[grid].astype(int), np.arange(len(grid))]
    # Partially remove broad location and demographic effects from density
    # features before fitting a supplemental effect.
    loc = star[grid].astype(int) * 12 + np.minimum(g[grid] * 12 // (g.max() + 1), 11)
    station = np.eye(24)[loc]
    position = np.c_[0.8 * (star[grid] - 0.5), 0.9 * station]
    years = age[grid]
    basis = np.exp(
        -0.5
        * (
            (years[:, None] - np.array([2, 8, 14, 19, 24, 32, 44, 60]))
            / [3.0, 3.0, 3.0, 4.0, 5.0, 7.0, 8.0, 13.0]
        )
        ** 2
    )
    destination = pd.get_dummies(route[grid], dtype=float).to_numpy()
    traits = np.c_[
        destination,
        basis,
        sleep[grid],
        years < 6,
        solo[grid],
        np.log(size[grid]),
        x.Age.isna().to_numpy()[grid],
    ]
    dem = np.c_[np.ones(len(grid)), 0.7 * traits, 0.2 * traits * (solo[grid, None] - 0.5)]
    combined = np.c_[dem, position, 0.25 * traits * (star[grid, None] - 0.5)]

    def expand(a):
        control = np.c_[traits, station]
        z = a - control @ np.linalg.solve(control.T @ control + np.eye(control.shape[1]), control.T @ a)
        return 0.1 * z / np.maximum(z.std(0), 0.015)

    same = expand(same)
    opposite = expand(opposite)
    dct = dict(
        demographic=dem,
        location=position,
        controlled=combined,
        matching=np.c_[combined, same],
        contrast=np.c_[combined, same - opposite],
        concordance=np.c_[combined, 0.5 * (same + opposite)],
    )
    # Share the participation signal across lanes and keep the same
    # location controls. The baseline removes the selection terms entirely.
    rates = np.mean(selection, axis=0)
    first = expand(rates[:, :3])
    second = expand(rates[:, 3:])
    shared = 0.5 * (first + second)
    dct.update(
        selection=np.c_[combined, shared],
        age_selection=np.c_[
            combined, shared, shared * (years[:, None] < 19), shared * (years[:, None] >= 35)
        ],
    )
    return pop, target, np.searchsorted(grid, np.arange(len(g))), dct, target & (sleep == 1)


def train(x, a, b, y):
    u = x[a]

    def objective(beta):
        margin = u @ beta
        return (np.logaddexp(0.0, margin) - y * margin).sum() + 0.5 * beta @ beta, u.T @ (
            expit(margin) - y
        ) + beta

    opt = minimize(
        objective,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-12, maxiter=250),
    )
    assert opt.success, opt.message
    return x[b] @ opt.x


def panels(s, info, split):
    ids, g, y, bases, matched = s
    pop, target, idx, tables, _ = info
    result = {k: np.zeros(len(ids)) for k in tables}
    valid = np.zeros(len(ids), bool)
    for t, q in split:
        assert not np.intersect1d(g[t], g[q]).size
        assert not valid[q].any()
        valid[q] = True
        a = t[pop[t]]
        b = q[target[q]]
        for key, x in tables.items():
            result[key][b] = train(x, idx[a], idx[b], y[a])
    return valid, result


def baseline(s, info):
    ids, g, y, bases, matched = s
    output = {}
    for prefix in ("fold", "alt"):
        split = [get_rows(prefix + str(i)) for i in range(5)]
        if prefix == "fold":
            split.append(get_rows("full"))
        valid, raw = panels(s, info, split)
        np.testing.assert_array_equal(valid[: len(y)], np.isfinite(bases[prefix][: len(y)]))
        output[prefix] = valid, raw
    return output


def change(info, output, bases, key, how, weight):
    _, target, _, _, sleep = info
    if key in ("selection", "age_selection"):
        target = sleep
    parts = {}
    for prefix, (valid, raw) in output.items():
        correction = raw[key] - (odds(bases[prefix]) if how == "blend" else raw["controlled"])
        parts[prefix] = np.where(valid, np.where(target, weight * correction, 0.0), np.nan)
    return parts


def compare(y, base, delta, select):
    a = odds(base[select])
    b = a + delta[select]
    ok = (a >= 0) == y[select]
    revised = (b >= 0) == y[select]
    sign = np.where(y[select], -1.0, 1.0)
    gain = (np.logaddexp(0.0, sign * a) - np.logaddexp(0.0, sign * b)).sum()
    return (int((~ok & revised).sum()), int((ok & ~revised).sum()), round(float(gain), 3))


def study(s, info, output):
    ids, g, y, bases, matched = s
    n = len(y)
    for key in info[3]:
        for how in ("blend",) if key in ("controlled", "demographic", "location") else ("blend", "increment"):
            for weight in (0.25, 0.5, 1.0):
                d = change(info, output, bases, key, how, weight)
                m = {
                    k: compare(y, base, z, np.flatnonzero(np.isfinite(base[:n])))
                    for k, base in bases.items()
                    for z in [d[k]]
                }
                test = bases["fold"][n:]
                count = int(np.sum((odds(test) + d["fold"][n:] >= 0) != (test >= 0.5)))
                print(
                    key,
                    how,
                    weight,
                    count,
                    m,
                    compare(y, bases["fold"], d["fold"], np.flatnonzero(matched)),
                    flush=True,
                )


# Frozen after 27 density comparisons followed by 12 selection comparisons.
# Only the single screening finalist is taken to the four-fold diagnostic.
# The three controls receive exactly the same eligibility and mixing weight.
FINALIST = "selection"
CHECKS = ("demographic", "location", "controlled", FINALIST)
WEIGHT = 0.25


def final(s, info, output):
    ids, g, y, bases, matched = s
    n = len(y)
    primary, alt = bases["fold"], bases["alt"]
    fresh = np.full(len(ids), np.nan)
    batches = []
    for k in range(4):
        with np.load(ROOT / f"artifacts/replication_d14/fold{k}.npz") as z:
            t, q = z["t"], z["q"]
            np.testing.assert_array_equal(z["ids"], ids[q])
            np.testing.assert_array_equal(np.sort(np.r_[t, q]), np.arange(n))
            assert np.isnan(fresh[q]).all()
            fresh[q] = expit(odds(z["pred"]).mean(0))
            batches.append((t, q))
    assert np.isfinite(fresh[:n]).all()
    limited = (*info[:3], {k: info[3][k] for k in CHECKS}, info[4])
    output = dict(output, fresh=panels(s, limited, batches))
    evaluated = dict(fold=primary, alt=alt, fresh=fresh)
    screen = {}
    results = {}
    target = info[4]
    for key in CHECKS:
        part = {}
        for name, (valid, models) in output.items():
            delta = WEIGHT * (models[key] - odds(evaluated[name]))
            part[name] = np.where(valid, np.where(target, delta, 0.0), np.nan)
            np.testing.assert_array_equal(np.isfinite(evaluated[name][:n]), np.isfinite(part[name][:n]))
        screen[key] = part
        row = {k: compare(y, b, part[k], np.flatnonzero(np.isfinite(b[:n]))) for k, b in evaluated.items()}
        row["fold4"] = compare(y, primary, part["fold"], np.flatnonzero(matched))
        row["test_changes"] = int(((odds(primary[n:]) + part["fold"][n:] >= 0) != (primary[n:] >= 0.5)).sum())
        results[key] = row
        print(key, row, flush=True)
    prior = screen["controlled"]
    d = screen[FINALIST]
    selected = results[FINALIST]
    contrast = {}
    for k, b in evaluated.items():
        contrast[k] = compare(
            y, expit(odds(b) + prior[k]), d[k] - prior[k], np.flatnonzero(np.isfinite(b[:n]))
        )
    active = odds(primary[n:]) + d["fold"][n:] >= 0
    ordinary = odds(primary[n:]) + prior["fold"][n:] >= 0
    contrast["test_changes"] = int((active != ordinary).sum())
    signature = hashlib.sha256(
        pd.DataFrame(dict(PassengerId=ids[n:], Transported=active)).to_csv(index=False).encode()
    ).hexdigest()
    archive = {
        json.loads(f.read_text()).get("file_sha256")
        for f in (ROOT / "reports").glob("*/online_attempts/*.json")
    }
    archive.update(
        hashlib.sha256(f.read_bytes()).hexdigest()
        for f in (ROOT / "artifacts").glob("proposal_d14_*/submission.csv")
    )
    # A tie in the primary screen alone is insufficient. Require positive
    # likelihood and classification confirmation and distinct test decisions.
    ok = all(selected[k][0] >= selected[k][1] and selected[k][2] > 0 for k in evaluated)
    retain = (
        ok
        and selected["fresh"][0] > selected["fresh"][1]
        and contrast["test_changes"] > 0
        and selected["test_changes"] > 0
        and signature not in archive
    )
    OUT.mkdir(exist_ok=True, parents=True)
    if retain:
        packet = dict(ids=ids[n:], delta=d["fold"][n:], **{k: v[:n] for k, v in d.items()})
        path = OUT / "selection.npz"
        np.savez_compressed(path, **packet)
        with np.load(path) as saved:
            for k, v in packet.items():
                np.testing.assert_array_equal(v, saved[k])
    report = dict(
        reference=59789584,
        screened=39,
        finalist=FINALIST,
        weight=WEIGHT,
        eligibility="G Earth solo with no observed positive charges and confirmed sleep",
        columns=["fixed", "harmed", "log_likelihood_gain"],
        results=results,
        selection_relative_to_controlled=contrast,
        duplicate=signature in archive,
        retained=retain,
        notes="All historical labels have been used for development. Four-fold results were only evaluated once the finalist and controls had been chosen.",
    )
    print(
        "incremental vs controlled",
        contrast,
        "duplicate",
        signature in archive,
        "retained",
        retain,
        flush=True,
    )
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        s = data()
        info = design(s[0], s[1])
        output = baseline(s, info)
        if "--scan" in sys.argv:
            study(s, info, output)
        final(s, info, output)
        print("peak MiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
