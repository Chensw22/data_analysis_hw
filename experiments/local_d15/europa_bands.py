"""Mask Europa cabin locations and compare exact and shifted price neighbors on visible decks."""

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import aligned_prices as ap, peer_prices
from experiments.local_d15.rounded_rank import ROOT, REPORT, FEES

PROTOCOL = "4f3c4755"
NAMES = ("base", "same", "raw", "offset", "split", "joined")
GAP = 124.963


def data():
    fields = ["PassengerId", "Age", "VIP", "Destination", "Cabin", "HomePlanet", *FEES]
    train, test = [
        pd.read_csv(ROOT / "data/official" / f"{s}.csv", usecols=fields) for s in ("train", "test")
    ]
    x = pd.concat([train, test], ignore_index=True)
    g = x.pop("PassengerId").str[:4].astype(int).to_numpy()
    x[["Deck", "CabinNumber", "Side"]] = x.pop("Cabin").str.split("/", expand=True)
    x["CabinNumber"] = pd.to_numeric(x.CabinNumber)
    for name in ("HomePlanet", "Deck", "Side", "Destination"):
        x[name] = x[name].astype("string")
    x["TotalPaid"] = x[FEES].sum(axis=1, min_count=5)
    assert "Transported" not in x
    eu = x.HomePlanet.eq("Europa").fillna(False).to_numpy(bool)
    decks = x.Deck.fillna("?").to_numpy()
    x.loc[np.isin(g, g[eu]), ["Deck", "Side", "CabinNumber"]] = pd.NA
    h, i, L, sd, a, r, _ = list(ap.inputs(x, g))[-1]
    valid = eu[i] & (decks[i] != "?")
    assert h == 2
    z = (L - ap.AGE[h, a] - ap.ROUTE[h, r])[valid]
    i, L, sd = i[valid], L[valid], sd[valid]
    age = x.Age.to_numpy()[i]
    size = np.bincount(g)[g[i]]
    vip = x.VIP.isin([True]).to_numpy(float)[i]
    X = np.column_stack(
        [
            age / 20,
            age < 18,
            age < 25,
            r[valid] == 0,
            vip,
            size,
            size == 1,
            size == 2,
            (L - 8500) / 500,
            ((L - 8500) / 1000) ** 2,
        ]
    ).astype(float)
    types, y = np.unique(decks[i], return_inverse=True)
    assert "".join(types) == "ABCDET" and (i < len(train)).sum() == 944 and len(i) == 1364
    ratio = peer_prices.features(x, g)[0][0, i]
    w = expit(logit(0.2) + ratio)
    orders, inv = np.unique(g[i], return_inverse=True)
    block = (g[i] - 1) // 128
    folds = dict(
        official=(i >= len(train)).astype(int),
        blocks=block % 5,
        random=(np.random.default_rng(20270217).permutation(len(orders)) % 5)[inv],
    )
    return i, g[i], folds, (X, L, z, sd, w, np.eye(len(types))[y])


def weights(t, q, L, z, sd):
    sigma = np.sqrt(sd[q, None] ** 2 + sd[None, t] ** 2 + 0.15**2)

    def kernel(d):
        return np.exp(-0.5 * (d / sigma) ** 2)

    d = z[q, None] - z[None, t]
    return kernel(d), kernel(L[q, None] - L[None, t]), kernel(d - GAP), kernel(d + GAP)


def predict(t, q, X, L, z, sd, w, Y, *, components=False):
    pi = Y[t].mean(0)
    assert (pi > 0).all()
    model = LogisticRegression(C=0.4, max_iter=500).fit(X[t], Y[t].argmax(1))

    def base(j):
        return (model.predict_proba(X[j]) + 0.0005) / (1 + 0.0005 * len(pi))

    source, p = base(t), base(q)

    def correct(K):
        out = p * (K @ Y[t] + 3 * pi) / (K @ source + 3 * pi)
        return out / out.sum(1, keepdims=True)

    same, raw, below, above = weights(t, q, L, z, sd)
    low = same * (1 - w[t])
    high = same * w[t]

    def mix(A, B):
        return (1 - w[q, None]) * correct(A) + w[q, None] * correct(B)

    if components:
        return correct(low + above * w[t]), correct(high + below * (1 - w[t]))
    return np.stack(
        [
            p,
            correct(same),
            correct(raw),
            correct(above + below),
            mix(low, high),
            mix(low + above * w[t], high + below * (1 - w[t])),
        ]
    )


def panel(g, fold, arrays, official=False):
    pred = np.full((len(NAMES), *arrays[-1].shape), np.nan)
    for k in [1] if official else range(5):
        t = np.flatnonzero(fold != k)
        q = np.flatnonzero(fold == k)
        assert not np.intersect1d(g[t], g[q]).size
        pred[:, q] = predict(t, q, *arrays)
    i = np.flatnonzero(fold == 1) if official else np.arange(len(g))
    np.testing.assert_allclose(pred[:, i].sum(2), 1, rtol=0, atol=1e-12)
    return i, pred[:, i]


def summarize(g, Y, P, official):
    y = Y.argmax(1)
    ll = np.log((Y * P).sum(2))
    mse = ((Y - P) ** 2).sum(2)
    group, inv = np.unique(g if official else (g - 1) // 128, return_inverse=True)
    n = len(group)
    count = np.random.default_rng(123).multinomial(n, np.ones(n) / n, 7500)

    def gain(v):
        total = np.bincount(inv, weights=v)
        return np.round([total.sum(), *np.quantile(count @ total, [0.025, 0.975])], 4).tolist()

    return {
        key: dict(
            correct=int((P[k].argmax(1) == y).sum()),
            ll=round(float(ll[k].sum()), 5),
            vs_base=gain(ll[k] - ll[0]),
            vs_same=gain(ll[k] - ll[1]),
            brier_gain=round(float((mse[0] - mse[k]).sum()), 5),
        )
        for k, key in enumerate(NAMES)
    }


def run():
    i, g, folds, arrays = data()
    result = {}
    for key, f in folds.items():
        official = key == "official"
        q, p = panel(g, f, arrays, official)
        stats = summarize(g[q], arrays[-1][q], p, official)
        result[key] = stats
        print(key, [(k, v["correct"], v["vs_base"], v["vs_same"]) for k, v in stats.items()], flush=True)
    a = result["official"]
    assert [a[k]["correct"] for k in ("base", "same")] == [173, 180]
    np.testing.assert_allclose(a["same"]["vs_base"], [24.272, 11.143, 39.375], atol=0.02)

    def passes(key, field):
        return all(result[s][key][field][1] > 0 for s in ("blocks", "random"))

    report = dict(
        protocol=PROTOCOL,
        stats=result,
        advance=passes("joined", "vs_same"),
        same=passes("same", "vs_base"),
        limits="The train to test comparison on visible cabin decks was explored in advance. No transport outcomes used.",
    )
    (REPORT / "europa_bands.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
