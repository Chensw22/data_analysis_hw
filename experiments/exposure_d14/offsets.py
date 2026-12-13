"""Does service mix shift the spatial risk profile of awake Earth payers?

Estimate the G-deck sleeper curve on each side from other training orders.
Use its odd and even differences at 5% and 10% of lane length to distinguish
a displaced peak from a broadened peak. Fit F separately as a transfer check:
there are only 11 confirmed Earth F sleepers among the 8693 training rows.
"""

import json
import resource
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.local_d14.evaluate import ART, ROOT, compare, odds
from experiments.local_d14.shortlist import archive
from experiments.zone_d14.run import FEES, data, get_rows

OUT = ART / "offsets_d14"


def design(ids, g):
    d = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{k}.csv", usecols=lambda c: c not in ("Name", "Transported"))
            for k in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(ids, d.PassengerId)
    lane = d.Cabin.str[0] + d.Cabin.str[-1]
    side = d.Cabin.str[-1].eq("S").to_numpy()
    number = pd.to_numeric(d.Cabin.str.split("/").str[1])
    x = (number / number.groupby(lane).transform("max").clip(lower=1)).to_numpy()
    fees = d[FEES].fillna(0.0).to_numpy()
    total = fees.sum(axis=1)
    shares = fees / np.maximum(total[:, None], 1.0)
    earth = d.HomePlanet.eq("Earth").to_numpy()
    on_g = d.Cabin.str[0].eq("G").to_numpy()
    sleep = earth & on_g & d.CryoSleep.eq(True).to_numpy()
    pay = earth & d.CryoSleep.eq(False).to_numpy() & (total > 0)
    scope = dict(G=pay & on_g, F=pay & d.Cabin.str[0].eq("F").to_numpy())
    # Common local and geographic controls in all arms.
    phase = np.nan_to_num(x, nan=0.5)
    broad = np.exp(-0.5 * ((phase[:, None] - np.linspace(0, 1, 7)) / 0.14) ** 2)
    demo = np.c_[
        np.ones(len(g)),
        side,
        0.4 * pd.get_dummies(d.Destination, dummy_na=True, dtype=float),
        0.3 * (np.bincount(g)[g] == 1),
        0.25 * np.log(np.bincount(g)[g]),
        d.Age.fillna(27).to_numpy() / 60,
        0.32 * broad,
        0.5 * broad * side[:, None],
    ]
    spend = np.c_[
        0.4 * np.log1p(fees),
        0.35 * (fees > 0),
        0.65 * shares,
        0.4 * d[FEES].isna(),
        0.35 * np.log1p(total),
        0.4 * np.tanh((fees - 400) / 300),
    ]
    return x, side, sleep, scope, np.c_[demo, spend], shares


def curve(t, rows, g, y, x, side, sleep):
    """One unit of mass per other sleeper booking. Also exclude training recipients' own groups."""
    donors = t[sleep[t]]
    center = np.empty(len(rows))
    paths = np.empty((2, len(rows), 4))
    for lane in (False, True):
        src = donors[side[donors] == lane]
        assert len(src) > 100
        # Aggregate to booking-level sleeper fractions. Kernel locations
        # use the mean berth position of sleepers on each booking.
        keys, inv, count = np.unique(g[src], return_inverse=True, return_counts=True)
        value = np.bincount(inv, weights=y[src]) / count
        place = np.bincount(inv, weights=x[src]) / count
        targets = np.flatnonzero(side[rows] == lane)
        for start in range(0, len(targets), 192):
            idx = targets[start : start + 192]
            query = rows[idx]
            other = g[query, None] != keys

            def at(z):
                # Reflect probes that cross either end of this physical lane.
                probe = 1 - np.abs(1 - z % 2)
                w = np.exp(-0.5 * ((probe[:, None] - place) / 0.045) ** 2) * other
                return (w @ value + 3.0) / (w.sum(axis=1) + 6.0)

            for j, phase in enumerate((x[query], (x[query] + 0.5) % 1)):
                base = at(phase)
                if j == 0:
                    center[idx] = base
                for k, step in enumerate((0.05, 0.10)):
                    left, right = at(phase - step), at(phase + step)
                    paths[j, idx, 2 * k] = 0.5 * (right - left)
                    paths[j, idx, 2 * k + 1] = 0.5 * (right + left) - base
    return center, paths


def fit(matrix, labels):
    train = matrix[: len(labels)]

    def objective(beta):
        a = train @ beta
        return (
            np.logaddexp(0.0, a).sum() - labels @ a + 0.5 * beta @ beta,
            train.T @ (expit(a) - labels) + beta,
        )

    fitted = minimize(
        objective,
        np.zeros(matrix.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 350, "ftol": 1e-11},
    )
    if not fitted.success:
        raise RuntimeError(fitted.message)
    return matrix[len(labels) :] @ fitted.x


def corrections(info, g, y, t, q):
    assert not np.intersect1d(g[t], g[q]).size
    x, side, sleep, scope, base, shares = info
    result = {}
    for deck, use in scope.items():
        train = t[use[t]]
        test = use[q]
        a = np.r_[train, q[test]]
        truth = y[train].astype(float)
        h, paths = curve(t, a, g, y, x, side, sleep)
        mix = shares[a] - shares[train].mean(0)
        # Already model service-dependent sensitivity at the true cabin.
        local = odds(h)
        controls = np.c_[base[a], local, 0.5 * local[:, None] * mix]
        direct = fit(controls, truth)
        for j, shift in enumerate(paths):
            common = np.c_[controls, 2 * shift]
            joint = np.c_[common, (3 * shift[:, :, None] * mix[:, None, :]).reshape(len(a), -1)]
            simple, full = fit(common, truth), fit(joint, truth)
            for name, gap in {
                "common": simple - direct,
                "service": full - simple,
                "both": full - direct,
            }.items():
                d = np.zeros(len(q))
                d[test] = 0.5 * gap
                result[(deck, name, j)] = d
    return result


def main():
    ids, g, y, _, refs, views = data()
    n = len(y)
    info = design(ids, g)
    bank = {}
    for tag, (expected, _) in views.items():
        t, q = get_rows(tag)
        np.testing.assert_array_equal(q, expected)
        part = "alt" if tag.startswith("alt") else "fold"
        for key, d in corrections(info, g, y, t, q).items():
            arrays = bank.setdefault(key, {p: np.full(len(g), np.nan) for p in refs})
            arrays[part][q] = d
        print(tag, flush=True)
    past = list(archive(ids[n:]).values())
    for f in (ART / "local_d14/shortlist").glob("*.csv"):
        table = pd.read_csv(f)
        np.testing.assert_array_equal(ids[n:], table.PassengerId)
        past.append(table.Transported.to_numpy())
    summary = dict(
        reference="59789584",
        exposure="Earth G sleeper training orders, excluding the recipient order. Earth G native and Earth F cross-deck transfer. Reused labels.",
        eligibility="Confirmed awake Earth with observed positive spend and cabin. Control is common displacement vs center. Service is service interaction vs common. Both includes common. Sham rotates only displacement probes by half a lane.",
        coverage={},
        results={},
    )
    keep = {}
    for deck, use in info[3].items():
        summary["coverage"][deck] = dict(
            primary=int((use[:n] & np.isfinite(refs["fold"][:n])).sum()),
            alt=int(use[:n].sum()),
            test=int(use[n:].sum()),
        )
        for method in ("common", "service", "both"):
            label = f"{deck}_{method}"
            record = {}
            summary["results"][label] = record
            for j, mode in enumerate(("real", "sham")):
                d = bank[deck, method, j]
                row = {}
                for part, p in refs.items():
                    ok = np.isfinite(p[:n])
                    np.testing.assert_array_equal(np.isfinite(d[part][:n]), ok)
                    row[part] = compare(y, p, d[part], np.flatnonzero(ok))
                    row[part]["fold_net"] = [
                        compare(y, p, d[part], views[part + str(i)][0])["net"] for i in range(5)
                    ]
                delta = d["fold"][n:]
                assert np.isfinite(delta).all() and not np.any(delta[~use[n:]])
                parent = refs["fold"][n:]
                prediction = odds(parent) + delta >= 0
                row["changed"] = int(((parent >= 0.5) != prediction).sum())
                row["duplicate"] = any(np.array_equal(prediction, a) for a in past)
                record[mode] = row
            row = record["real"]
            # The negative control itself is never a candidate.
            if (
                method != "common"
                and row["changed"]
                and not row["duplicate"]
                and all(row[k]["net"] > 0 and row[k]["log_gain"] > 0 for k in refs)
            ):
                keep[label] = (deck, method)
            print(label, record, flush=True)
    OUT.mkdir(exist_ok=True)
    if keep:
        fresh = np.full(n, np.nan)
        shifts = {key: np.full(n, np.nan) for key in bank}
        for i in range(4):
            with np.load(ART / f"replication_d14/fold{i}.npz") as z:
                q, t = z["q"], z["t"]
                np.testing.assert_array_equal(z["ids"], ids[q])
                assert np.isnan(fresh[q]).all()
                fresh[q] = expit(odds(z["pred"]).mean(0))
            for k, d in corrections(info, g, y, t, q).items():
                shifts[k][q] = d
        assert np.isfinite(fresh).all()
        for label, (deck, method) in keep.items():
            record = summary["results"][label]
            for j, mode in enumerate(("real", "sham")):
                shift = shifts[deck, method, j]
                assert np.isfinite(shift).all()
                record[mode]["fresh"] = compare(y, fresh, shift, np.arange(n))
            r = record["real"]["fresh"]
            beats_sham = all(record["real"][p]["net"] > record["sham"][p]["net"] for p in (*refs, "fresh"))
            if r["net"] > 0 and r["log_gain"] > 0 and beats_sham:
                d = bank[deck, method, 0]
                np.savez_compressed(
                    OUT / f"{label}.npz",
                    ids=ids[n:],
                    delta=d["fold"][n:],
                    fold=d["fold"][:n],
                    alt=d["alt"][:n],
                    fresh=shifts[deck, method, 0],
                )
            print("fresh", label, r, "beats sham", beats_sham)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["coverage"], "peak RSS MiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
