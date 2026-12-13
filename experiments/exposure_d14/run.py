"""Fit regional exposure as a second chance of transportation.

The association between location and transport may be weak or strong at a
given level of baseline risk. Estimate a passenger-specific susceptibility
and a separate smooth exposure profile on each side of each deck. Compare
against the same design with no effect modification or additive log odds.
"""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from experiments.zone_d14.run import data, get_rows, FEES
from experiments.local_d14.evaluate import ART, ROOT, compare, odds
from experiments.local_d14.shortlist import archive


def encode(ids, g):
    df = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{f}.csv", usecols=lambda x: x not in ("Name", "Transported"))
            for f in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(df.PassengerId, ids)

    def cat(series):
        return pd.get_dummies(series.fillna("?"), dtype=float).to_numpy()

    cabin = df.Cabin.fillna(df.Cabin.groupby(g).transform("first"))
    lane = cabin.str[0] + cabin.str[-1]
    deck = cat(cabin.str[0])
    area = cat(lane)
    number = pd.to_numeric(cabin.str.split("/").str[1])
    phase = (number / number.groupby(lane).transform("max").clip(lower=1)).fillna(0.5).to_numpy()
    basis = np.exp(-0.5 * ((phase[:, None] - np.linspace(0, 1, 13)) / 0.086) ** 2)
    position = (area[:, :, None] * basis[:, None, :]).reshape(len(ids), -1)
    position = 0.98 * position * (cabin.notna().to_numpy())[:, None]
    raw = df[FEES].to_numpy()
    missing = np.isnan(raw)
    fees = np.nan_to_num(raw)
    total = fees.sum(1)
    active = total > 0
    home = cat(df.HomePlanet.fillna(df.HomePlanet.groupby(g).transform("first")))
    sleep = df.CryoSleep.eq(True).to_numpy()
    age = df.Age.fillna(27).to_numpy()
    family = np.bincount(g)[g]
    demo = np.c_[
        np.ones(len(g)),
        0.55 * home,
        0.3 * cat(df.Destination),
        0.23 * np.log(family),
        0.2 * (family == 1),
        0.4 * df.VIP.eq(True).to_numpy(),
        0.28 * np.exp(-0.5 * ((age[:, None] - [3, 10, 16, 22, 30, 45, 65]) / [4, 3, 4, 6, 9, 10, 12]) ** 2),
    ]
    funds = np.c_[
        0.3 * missing,
        0.3 * np.log1p(fees),
        0.4 * (fees > 0),
        0.53 * fees / (1 + total[:, None]),
        0.4 * np.log1p(total),
        0.45 * np.tanh((fees - 500) / 300),
        0.28 * np.minimum(fees / 1500, 2),
    ]
    standard = np.c_[
        demo,
        0.75 * deck,
        0.4 * area,
        1.0 * sleep,
        0.42 * df.CryoSleep.isna().to_numpy(),
        0.7 * (~active),
        0.9 * deck * (~active)[:, None],
        0.4 * home * sleep[:, None],
        0.2 * demo * active[:, None],
        funds,
        (0.16 * home[:, :, None] * funds[:, None, :]).reshape(len(g), -1),
    ]
    # Prior mean 0.88 if no recorded charge and 0.5 otherwise. Same starting
    # exposure in every lane, with regularization around its training fit.
    receptivity = np.c_[0.6 * demo, 0.6 * funds, 0.32 * sleep, 0.5 * active, 0.3 * deck, 0.2 * area]
    return (standard, position, receptivity, 2.0 * (~active)), active


def fit(design, y, t, q, control):
    x, z, w, offset = (a[t] for a in design)
    a = x.shape[1]
    b = a + z.shape[1]
    dim = b if control else b + w.shape[1]

    def probability(params, x, z, w, offset):
        baseline = x @ params[:a]
        field = z @ params[a:b]
        if control == "additive":
            p = expit(baseline + field)
            return p, p * (1 - p), p * (1 - p), None, None
        p0 = expit(baseline)
        pulse = expit(field - 2.6)
        scale = expit(offset if control == "fixed" else offset + w @ params[b:])
        extra = (1 - p0) * pulse * scale
        p = p0 + extra
        return p, (1 - p) * p0, extra * (1 - pulse), extra * (1 - scale), pulse

    def objective(theta):
        p, dx, dz, dw, _ = probability(theta, x, z, w, offset)
        p = p.clip(1e-10, 1 - 1e-10)
        r = (p - y[t]) / (p * (1 - p))
        grad = [x.T @ (r * dx), z.T @ (r * dz)]
        if not control:
            grad.append(w.T @ (r * dw))
        return 0.5 * theta @ theta - np.log(np.where(y[t], p, 1 - p)).sum(), np.concatenate(grad) + theta

    result = minimize(
        objective, np.zeros(dim), method="L-BFGS-B", jac=True, options=dict(maxiter=500, ftol=1e-10)
    )
    if not result.success:
        raise RuntimeError(result.message)
    p, _, _, _, pulse = probability(result.x, *(d[q] for d in design))
    return odds(p), pulse


def corrections(design, pay, y, t, q, p):
    prop, risk = fit(design, y, t, q, None)
    static, _ = fit(design, y, t, q, "fixed")
    additive, _ = fit(design, y, t, q, "additive")
    raw = prop - odds(p)
    effects = dict(direct=raw, varying=prop - static, nonlinear=prop - additive)
    results = {}
    for key, shift in effects.items():
        # Only move toward the fitted alternative, and do not move further
        # than the difference from the corresponding control.
        update = np.where(shift * raw > 0, np.sign(shift) * np.minimum(abs(shift), abs(raw)), 0.0)
        for tag, gate in [
            ("all", np.ones(len(q), bool)),
            ("charged", pay[q]),
            ("high", risk >= 0.45),
            ("low", risk < 0.45),
        ]:
            results[key + "_" + tag] = 0.4 * gate * update
    return results


def run(encode_model, correct, out):
    ids, g, y, _, refs, views = data()
    n = len(y)
    design, pay = encode_model(ids, g)
    changes = {}
    for tag in views:
        t, q = get_rows(tag)
        assert not np.intersect1d(g[t], g[q]).size
        key = "alt" if tag.startswith("alt") else "fold"
        for label, d in correct(design, pay, y, t, q, refs[key][q]).items():
            changes.setdefault(label, {k: np.full(len(g), np.nan) for k in refs})[key][q] = d
        print(tag, flush=True)
    past = list(archive(ids[n:]).values())
    for csv in (ART / "local_d14/shortlist").glob("*.csv"):
        frame = pd.read_csv(csv)
        np.testing.assert_array_equal(frame.PassengerId, ids[n:])
        past.append(frame.Transported.to_numpy())
    records = {}
    candidates = []
    for label, shifts in changes.items():
        row = {}
        for k, p in refs.items():
            a = np.flatnonzero(np.isfinite(p[:n]))
            np.testing.assert_array_equal(a, np.flatnonzero(np.isfinite(shifts[k][:n])))
            row[k] = compare(y, p, shifts[k], a)
            row[k]["fold_net"] = [compare(y, p, shifts[k], views[f"{k}{j}"][0])["net"] for j in range(5)]
        base = refs["fold"][n:]
        delta = shifts["fold"][n:]
        assert np.isfinite(delta).all()
        proposed = odds(base) + delta >= 0
        row["changed"] = int((proposed != (base >= 0.5)).sum())
        row["duplicate"] = any(np.array_equal(proposed, v) for v in past)
        print(label, row, flush=True)
        records[label] = row
        if (
            row["changed"]
            and not row["duplicate"]
            and all(row[k]["net"] > 0 and row[k]["log_gain"] > 0 for k in refs)
        ):
            candidates.append(label)
    out.mkdir(exist_ok=True)
    if candidates:
        fresh = np.full(n, np.nan)
        d = {k: np.full(n, np.nan) for k in candidates}
        for i in range(4):
            with np.load(ART / f"replication_d14/fold{i}.npz") as z:
                t, q = z["t"], z["q"]
                np.testing.assert_array_equal(z["ids"], ids[q])
                assert not np.intersect1d(g[t], g[q]).size and np.isnan(fresh[q]).all()
                fresh[q] = expit(odds(z["pred"]).mean(0))
            pred = correct(design, pay, y, t, q, fresh[q])
            for label in candidates:
                d[label][q] = pred[label]
        for label in candidates:
            assert np.isfinite(d[label]).all()
            row = compare(y, fresh, d[label], np.arange(n))
            records[label]["fresh"] = row
            print(label, row, flush=True)
            if row["net"] > 0 and row["log_gain"] > 0:
                a = changes[label]
                np.savez_compressed(
                    out / f"{label}.npz",
                    ids=ids[n:],
                    delta=a["fold"][n:],
                    fold=a["fold"][:n],
                    alt=a["alt"][:n],
                    fresh=d[label],
                )
    (out / "summary.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    from experiments.exposure_d14 import venue

    with threadpool_limits(1):
        run(encode, corrections, ART / "exposure_d14")
        run(venue.encode, venue.corrections, ART / "venue_d14")
