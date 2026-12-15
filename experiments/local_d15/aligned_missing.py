"""Predict a masked charge by moving reference totals between age and itinerary groups."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d14 import aligned_prices as ap, deck_imputation as di
from experiments.local_d14.roster_contrasts import ROOT, FEES
from experiments.local_d15.child_sleep import REPORT

PROTOCOL = "c88b87e4"
NAMES = ("mix", "raw", "aligned", "reversed")


def data():
    fields = ["PassengerId", "HomePlanet", "Age", "Destination", "Cabin", *FEES]
    x = pd.concat(
        [pd.read_csv(ROOT / "data/official" / f"{name}.csv", usecols=fields) for name in ("train", "test")],
        ignore_index=True,
    )
    assert "Transported" not in x
    g = x.PassengerId.str[:4].astype(int).to_numpy()
    age = np.digitize(x.Age, [18, 25])
    route = (
        x.Destination.map({"55 Cancri e": 0, "PSO J318.5-22": 1, "TRAPPIST-1e": 2}).fillna(-1).to_numpy(int)
    )
    deck = x.Cabin.str[0].fillna("?").to_numpy()
    fees = x[FEES].to_numpy(float)
    valid = x.Age.notna().to_numpy() & (route >= 0) & (deck != "?") & (fees.sum(1) > 0)
    orders, inv = np.unique(g, return_inverse=True)
    fold = (np.random.default_rng(di.SEED).permutation(len(orders)) % 5)[inv]
    for h, name in enumerate(ap.HOME):
        delta = (ap.AGE[h, age] + ap.ROUTE[h, route]) / 1000
        i = np.flatnonzero(valid & np.isfinite(delta) & x.HomePlanet.eq(name).to_numpy())
        assert len(i) == (3580, 1218, 1364)[h]
        yield name, i, fold, g, (fees, deck, age, route, delta, di.missing_share.ALPHA[h])


def kernels(t, q, m, fees, deck, age, route, delta, alpha, g=None):
    hidden = fees[q].copy()
    hidden[np.arange(len(q)), m] = 0
    a = alpha[m, None]
    b, s = di.joint_prices.amounts(fees[t], alpha, True)
    v, e = di.joint_prices.amounts(hidden, alpha, True)
    subtotal = v[:, None] - a / (1 + a)
    var = e[:, None] ** 2 - a / ((a + 2) * (1 + a) ** 2)
    different = np.ones((len(q), len(t)), bool) if g is None else g[t] != g[q, None]
    same = different & (deck[t] == deck[q, None])
    exact = same & (age[t] == age[q, None]) & (route[t] == route[q, None])
    count = same.sum(1, keepdims=True)
    pool = different / different.sum(1, keepdims=True)
    prior = 32 * np.where(count > 0, 0.8 * same / np.maximum(1, count) + 0.2 * pool, pool) + exact

    def support(ratio):
        total = np.broadcast_to(b * ratio, same.shape)
        width = np.sqrt(3 * (var + (s * ratio) ** 2))
        gap = total - subtotal
        hi = np.maximum(gap + width, 0)
        lo = np.maximum(gap - width, 0)
        base = prior * total ** (1 - alpha.sum()) / (2 * width)
        return total, base, lo, hi

    return subtotal, a, np.exp(delta[q, None] - delta[t]), support


def recovery(t, q, m, *params):
    subtotal, a, ratio, kernel = kernels(t, q, m, *params)

    def support(scale):
        total, base, lo, hi = kernel(scale)
        mass = hi**a
        return total, base * (mass - lo**a), base * (mass - np.minimum(hi, np.maximum(251, lo)) ** a)

    def predict(total, w, tail):
        j = np.argsort(total, axis=1)
        cdf = np.cumsum(np.take_along_axis(w, j, axis=1), axis=1)
        norm = w.sum(1)
        med = np.argmax(cdf >= 0.5 * norm[:, None], axis=1)
        rows = np.arange(len(q))
        v = total[rows, j[rows, med]]
        share = np.maximum(0, 1 - subtotal[:, 0] / v) * (norm > 0)
        prob = tail.sum(1) / np.where(norm > 0, norm, 1.0)
        return np.stack([share, prob, norm == 0])

    raw = support(1.0)
    aligned = support(ratio)
    both = tuple(np.hstack(v) for v in zip(raw, aligned, strict=True))
    return np.stack([predict(*z) for z in (both, raw, aligned, support(1.0 / ratio))])


def score(i, fold, g, params):
    fees = params[0]
    rows, results = [], []
    for k in range(5):
        t = i[fold[i] != k]
        q = i[fold[i] == k]
        assert not np.intersect1d(g[t], g[q]).size
        total = fees[q].sum(1)
        j, m = np.where(total[:, None] > fees[q])
        for start in range(0, len(j), 64):
            sel = slice(start, start + 64)
            ask, item = q[j[sel]], m[sel]
            a = recovery(t, ask, item, *params)
            actual = fees[ask, item]
            a[:, 0] = np.abs(a[:, 0] - actual / total[j[sel]])
            a[:, 1] = (a[:, 1] - (actual > 250)) ** 2
            rows.append(ask)
            results.append(a)
        print(k, len(q), len(j), flush=True)
    return g[np.concatenate(rows)], np.concatenate(results, axis=2)


def summarize(group, errors):
    orders, inv = np.unique(group, return_inverse=True)
    delta = errors[1, :2] - errors[0, :2]
    mat = np.stack([np.bincount(inv, weights=z) for z in [*delta, np.ones(len(group))]], axis=1)
    rng = np.random.default_rng(20270225)
    batch = []
    for _ in range(100):
        v = mat[rng.integers(len(orders), size=(100, len(orders)))].sum(1)
        batch.append(v[:, :2] / v[:, 2, None])
    interval = np.quantile(np.vstack(batch), [0.025, 0.975], axis=0).T
    return dict(
        n=len(group),
        orders=len(orders),
        share_mae=errors[:, 0].mean(1).tolist(),
        brier_250=errors[:, 1].mean(1).tolist(),
        outside=errors[:, 2].sum(1).astype(int).tolist(),
        gain=np.c_[delta.mean(1), interval].tolist(),
    )


def run():
    groups = []
    results = []
    out = {}
    old = json.loads((REPORT / "partial_charge.json").read_text())["masked"]
    for name, i, fold, g, params in data():
        group, errors = score(i, fold, g, params)
        groups.append(group)
        results.append(errors)
        out[name] = summarize(group, errors)
        print(name, out[name], flush=True)
    for key, n in (("earth_mars", 2), ("all", 3)):
        out[key] = summarize(np.concatenate(groups[:n]), np.concatenate(results[:n], axis=2))
        print(key, out[key], flush=True)
    for key, prev in (("Earth", "Earth"), ("Mars", "Mars"), ("earth_mars", "all")):
        assert out[key]["n"] == old[prev]["n"]
        for field in ("share_mae", "brier_250", "outside"):
            np.testing.assert_allclose(out[key][field][1], old[prev][field][0], atol=1e-10, rtol=0)
    advance = all(v[1] > 0 for v in out["all"]["gain"]) and all(v[0] > 0 for v in out["earth_mars"]["gain"])
    report = dict(
        protocol=PROTOCOL,
        names=NAMES,
        metrics=["share_mae", "brier_250"],
        gain_columns=["raw_minus_mix", "lower", "upper"],
        results=out,
        advance=advance,
        limits="Only observable complete bills were masked. Natural missingness may differ and this task does not evaluate transport.",
    )
    (REPORT / "aligned_missing.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
