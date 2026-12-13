"""Substitution and unexpected outcomes among Earth F mixed receipts.

Conditional budget percentiles come from other bookings' complete receipts.
Measure the premium or discount of a power aggregate relative to a sum. Test
side-specific substitution and a flexible departure from the budget midpoint.
As an alternative to a linear logit shift, allow the odds of a departure from
the standard spending response to depend on the very same features.
"""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from experiments.local_d14.evaluate import setup, compare, odds
from experiments.receipt_index_directions_d05.run import FEES, get_rows

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
OUT = ART / "farefront_d14"


def roster(ids, g):
    df = pd.concat(
        [
            pd.read_csv(
                ROOT / f"data/official/{p}.csv",
                usecols=["PassengerId", "HomePlanet", "Cabin", "Age", "Destination", *FEES],
            )
            for p in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(ids, df.PassengerId)
    bills = df[FEES].to_numpy()
    total = bills.sum(1)
    use = df.HomePlanet.eq("Earth").to_numpy() & df.Cabin.str[0].eq("F").to_numpy()
    paid = use & (total > 0)
    retail = np.nansum(bills[:, 1:3], axis=1)
    other = np.nansum(bills[:, [0, 3, 4]], axis=1)
    mixed = use & (retail > 0) & (other > 0)
    side = np.where(df.Cabin.str[-1] == "S", 1.0, -1.0)
    age = df.Age.fillna(26).to_numpy()
    dest = df.Destination.fillna("?").to_numpy()
    size = np.bincount(g)[g]
    controls = np.c_[
        np.ones(len(ids)),
        side,
        (age - 28) / 18,
        age < 18,
        age >= 40,
        np.log(size),
        pd.get_dummies(df.Destination, dummy_na=True, dtype=float),
    ]
    return bills, paid, mixed, age, dest, side, size, controls


def quantiles(info, g, t, ask):
    bills, paid, mixed, age, dest, side, size, _ = info
    total = bills.sum(1)
    donors = t[paid[t]]
    donors = donors[np.argsort(total[donors])]
    threshold = []
    for a in np.array_split(ask, len(ask) // 96 + 1):
        gap = (age[a, None] - age[donors]) / 9.0
        weight = 0.2 + 0.8 * np.exp(-0.5 * gap**2)
        weight *= np.where(dest[a, None] == dest[donors], 1.0, 0.25)
        weight *= np.where(side[a, None] == side[donors], 1.0, 0.35)
        weight *= np.where(size[a, None] == size[donors], 1.0, 0.6)
        weight[g[a, None] == g[donors]] = 0
        cdf = weight.cumsum(axis=1)
        assert (cdf[:, -1] > 0).all()
        cdf /= cdf[:, -1:]
        threshold.append(np.column_stack([total[donors[(cdf < q).sum(1)]] for q in [0.1, 0.5, 0.9]]))
    return np.vstack(threshold).T


def design(info, g, t, ask):
    bills, _, _, _, _, side, _, controls = info
    b = bills[ask]
    cash = np.nan_to_num(b)
    lower, budget, upper = quantiles(info, g, t, ask)
    total = cash.sum(1)
    # Spending at a missing field is unknown. Permit nonlinear substitutions
    # on observed services, but use no overrun signal without the entire receipt.
    full = np.isfinite(b).all(1)
    up = np.clip((total - budget) / np.maximum(upper - budget, 50), 0, 2) * full
    down = np.clip((budget - total) / np.maximum(budget - lower, 50), 0, 2) * full
    s = side[ask, None]

    def aggregate(x, power):
        return np.log1p(12 * (x**power).sum(1) ** (1 / power) / budget)

    def premium(x):
        v = aggregate(x, 1)
        return np.c_[aggregate(x, 0.5) - v, v - aggregate(x, 2)]

    retail, personal = cash[:, 1:3], cash[:, [0, 3, 4]]
    linear = np.c_[aggregate(retail, 1), aggregate(personal, 1)]
    nonlinear = np.c_[premium(retail), premium(personal)]
    z = np.log1p(cash / 40)
    raw = np.c_[controls[ask], np.isnan(b), z, z > 0, linear, linear * s, np.log(budget / 800), up, down]
    substitution = np.c_[nonlinear, nonlinear * s]
    boundary = np.c_[np.ones(len(ask)), nonlinear, linear]
    over = np.c_[up[:, None] * boundary, down[:, None] * boundary]
    return raw, substitution, over, controls[ask]


def rescale(a, n):
    return a / np.maximum(a[:n].std(axis=0), 0.25)


def train_logit(x, labels):
    n = len(labels)

    def objective(w):
        sc = x[:n] @ w
        return (np.logaddexp(0, sc) - sc * labels).sum() + 6 * (w @ w), x[:n].T @ (
            expit(sc) - labels
        ) + 12 * w

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 250})
    assert fit.success
    return x @ fit.x


def exception(logit, context, x, y):
    # An exception component ignores the usual consumption response. Its
    # prior mass is 10 percent. Estimate departure rates on an inner
    # booking-held forecast, not on the fitted training probabilities.
    n = len(y)

    def unpack(w):
        return np.split(w, [x.shape[1]])

    def pred(w, q):
        u, v = unpack(w)
        rate = expit(-np.log(9) + x[q] @ u)
        generic = expit(context[q] @ v)
        main = expit(logit[q])
        return rate * generic + (1 - rate) * main, rate, generic, main

    def obj(w):
        p, r, h, m = pred(w, slice(0, n))
        common = (p - y) / (p * (1 - p))
        ll = -np.log(np.where(y, p, 1 - p)).sum()
        grad = np.r_[x[:n].T @ (common * (h - m) * r * (1 - r)), context[:n].T @ (common * r * h * (1 - h))]
        return ll + 3 * (w @ w), grad + 6 * w

    trained = minimize(obj, np.zeros(x.shape[1] + context.shape[1]), method="L-BFGS-B", jac=True)
    assert trained.success
    return odds(pred(trained.x, slice(n, None))[0])


def fit_fold(info, g, y, t, q):
    assert not np.isin(g[t], g[q]).any()
    mixed = info[2]
    t = t[mixed[t]]
    keep = mixed[q]
    n = len(t)
    raw, curve, over, context = design(info, g, t, np.r_[t, q[keep]])
    raw, curve, over = [rescale(v, n) for v in (raw, curve, over)]
    labels = y[t].astype(float)
    a = train_logit(raw, labels)
    b = train_logit(np.c_[raw, curve], labels)
    c = train_logit(np.c_[raw, curve, over], labels)
    for k in range(4):
        h = np.flatnonzero(g[t] % 4 == k)
        tr = np.flatnonzero(g[t] % 4 != k)
        assert not np.isin(g[t[tr]], g[t[h]]).any()
        a[h] = train_logit(raw[np.r_[tr, h]], labels[tr])[-len(h) :]
    c0 = exception(a, context, context, labels)
    c1 = exception(a, context, np.c_[context, curve], labels)
    c2 = exception(a, context, np.c_[context, curve, over], labels)
    parts = {
        "substitute": b[n:] - a[n:],
        "boundary": c[n:] - b[n:],
        "adaptive": c[n:] - a[n:],
        "exception_shape": c1 - c0,
        "exception_boundary": c2 - c1,
        "exception_joint": c2 - c0,
    }
    out = {}
    for key, val in parts.items():
        d = np.zeros(len(q))
        d[keep] = 0.5 * val
        out[key] = d
    return out


def evaluate(y, base, d, rows):
    record = compare(y, base, d, rows)
    certain = rows[np.abs(base[rows] - 0.5) >= 0.4]
    wrong = certain[(base[certain] >= 0.5) != y[certain]]
    record["confident_errors"] = len(wrong)
    record["toward_correct"] = int(np.sum(np.where(y[wrong], 1, -1) * d[wrong] > 0))
    record["confident_gain"] = compare(y, base, d, certain)["log_gain"]
    return record


def csvhash(ids, labels):
    b = pd.DataFrame(dict(PassengerId=ids, Transported=labels)).to_csv(index=False)
    return hashlib.sha256(b.encode()).hexdigest()


def main():
    s = setup()
    ids, g, y, current, held, views, anchors, gates = s
    n = len(y)
    info = roster(ids, g)
    mixed = info[2]
    with np.load(ART / "local_d14/reference.npz") as z:
        ref = z["primary"]
        for k, a in [("ids", ids), ("group", g), ("known", anchors["fold"][2]), ("y", y)]:
            np.testing.assert_array_equal(z[k], a)
        np.testing.assert_allclose(current[n:], ref[n:], atol=1e-12, rtol=0)
    data = {}
    for tag in views:
        t, q = get_rows(tag)
        for name, v in fit_fold(info, g, y, t, q).items():
            d = data.setdefault(name, {"fold": np.full(n, np.nan), "alt": np.full(n, np.nan)})
            if tag == "full":
                np.testing.assert_array_equal(q, np.arange(n, len(ids)))
                d["delta"] = v
            else:
                d[tag[:-1]][q] = v
    hashes = {
        json.loads(p.read_text()).get("file_sha256")
        for p in (ROOT / "reports").glob("*/online_attempts/*.json")
    }
    hashes.update(
        hashlib.sha256(p.read_bytes()).hexdigest() for p in ART.glob("proposal_d14_*/submission.csv")
    )
    results = {}
    for name, d in data.items():
        pred = odds(current[n:]) + d["delta"] >= 0
        h = csvhash(ids[n:], pred)
        record = dict(csv_sha256=h, duplicate=h in hashes, changes=int(np.sum(pred != (current[n:] >= 0.5))))
        for key, base in [("fold", ref), ("alt", anchors["alt"][1])]:
            use = anchors[key][2]
            np.testing.assert_array_equal(np.isfinite(d[key]), use)
            q = np.flatnonzero(use & mixed[:n])
            result = evaluate(y, base, d[key], q)
            result["rows"] = len(q)
            result["net_folds"] = [compare(y, base, d[key], views[f"{key}{i}"][0])["net"] for i in range(5)]
            record[key] = result
        record["matched"] = compare(y, ref, d["fold"], np.flatnonzero(held))
        results[name] = record
        print(name, record, flush=True)
    report = dict(
        reference="59789584",
        screen="Earth, F deck, both service families positive. "
        "Six contrasts, fixed half transfer. Reused validation labels. "
        "Fresh predictions are used only after shortlisting.",
        results=results,
    )
    possible = [
        name
        for name, m in results.items()
        if not m["duplicate"]
        and m["changes"] > 0
        and all(m[key]["net"] > 0 and m[key]["log_gain"] > 0 for key in ("fold", "alt"))
    ]
    names = sorted(possible, key=lambda k: -results[k]["fold"]["net"])[:2]
    report["shortlisted"] = names
    OUT.mkdir(parents=True, exist_ok=True)
    if names:
        confirm(ids, g, y, info, names, data, report)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


def confirm(ids, g, y, info, names, data, report):
    base = np.full(len(y), np.nan)
    for name in names:
        data[name]["fresh"] = np.full(len(y), np.nan)
    for i in range(4):
        with np.load(ART / f"replication_d14/fold{i}.npz") as z:
            q, t = z["q"], z["t"]
            np.testing.assert_array_equal(z["ids"], ids[q])
            assert np.isnan(base[q]).all()
            base[q] = expit(odds(z["pred"]).mean(0))
        local = fit_fold(info, g, y, t, q)
        for name in names:
            data[name]["fresh"][q] = local[name]
    assert np.isfinite(base).all()
    for name in names:
        result = evaluate(y, base, data[name]["fresh"], np.flatnonzero(info[2][: len(y)]))
        report["results"][name]["fresh"] = result
        print("fresh", name, result)
        if result["net"] > 0 and result["log_gain"] > 0:
            np.savez_compressed(OUT / (name + ".npz"), ids=ids[len(y) :], **data[name])


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
