"""Adult age and position in Earth parties. No test outcomes or estimated passenger roles."""

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from scipy.special import log_expit, expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14.roster_contrasts import ROOT, FEES
from experiments.local_d15.full_roster import rn, sc, cv

NAMES = ("interaction", "position", "age", "pooled")
SEED = 20270217
DRAWS = 999


def sleep(s, young, position, size, dest, orders, test):
    a = np.column_stack([young, position, pd.get_dummies(size), pd.get_dummies(dest)])
    b = np.c_[a, position * np.where(young, 1, -1)]
    results = {}
    for name, f in (("even", orders % 2 == 0), ("test", test)):
        for key, q in ((name, f), ("other_" + name, ~f)):
            assert not np.intersect1d(orders[q], orders[~q]).size

            def score(X):
                reg = LogisticRegression(C=0.25, tol=1e-10).fit(X[~q], s[~q])
                return log_expit((2 * s[q] - 1) * reg.decision_function(X[q])).sum()

            results[key] = dict(n=int(q.sum()), log_gain=round(float(score(b) - score(a)), 6))
    return results


def features():
    cols = ["PassengerId", "HomePlanet", "Age", "Destination", "CryoSleep", *FEES]
    raw = [pd.read_csv(ROOT / "data/official" / (name + ".csv"), usecols=cols) for name in ("train", "test")]
    n = len(raw[0])
    df = pd.concat(raw, ignore_index=True)
    g = df.PassengerId.str[:4].astype(int).to_numpy()
    size = np.bincount(g)[g]
    rank = df.PassengerId.str[-2:].astype(int).to_numpy() - 1
    use = (
        df.HomePlanet.eq("Earth") & (df.Age >= 18) & df.Destination.notna() & df.CryoSleep.notna()
    ).to_numpy() & (size > 1)
    i = np.flatnonzero(use)
    r = 2 * rank[i] / (size[i] - 1) - 1
    young = df.Age.to_numpy()[i] < 25
    status = df.CryoSleep.to_numpy()[i].astype(int)
    reported = []
    for band in (young, ~young):
        for side in (r < 0, r == 0, r > 0):
            j = band & side
            reported.append([int(j.sum()), int(status[j].sum())])
    cv.equal(reported, [[209, 42], [37, 15], [194, 60], [346, 115], [76, 25], [343, 94]])
    check = sleep(status, young, r, size[i], df.Destination.to_numpy()[i], g[i], i >= n)
    paid = df[FEES].fillna(0).sum(axis=1).to_numpy()[i] > 0
    rng = np.random.default_rng(SEED)
    perm = np.full((DRAWS, len(i)), np.nan)
    for order in np.unique(g[i]):
        j = np.flatnonzero(g[i] == order)
        m = size[i[j[0]]]
        cv.equal(np.sort(rank[g == order]), np.arange(m))
        draw = rng.random((DRAWS, m)).argsort(1)
        perm[:, j] = 2 * draw[:, rank[i[j]]] / (m - 1) - 1
    assert np.isfinite(perm).all()
    a = np.where(young, 1, -1)
    z = np.vstack([a * r, r, a, a * r, perm * a])
    aux = dict(
        n=len(i),
        counts=reported,
        sleep=check,
        paid_train=int(paid[i < n].sum()),
        paid_test=int(paid[i >= n].sum()),
    )
    return df.PassengerId.to_numpy(str), g, i[i < n], paid[i < n], z[:, i < n], aux


def estimates(args, fold, i, paid, z):
    x, y, g, ids = args
    delta = np.full_like(z, np.nan)
    bets = []
    for k, (t, q, p) in enumerate(rn.signed_tariff.teachers("new", x, y, g, ids, fold)):
        cv.equal(t, np.flatnonzero(fold != k))
        cv.equal(q, np.flatnonzero(fold == k))
        assert not np.intersect1d(g[t], g[q]).size
        d = y[t] - p
        w = p * (1 - p)
        coeff = []
        for mask in (paid, ~paid, np.ones_like(paid)):
            ref = mask & (fold[i] != k)
            ask = mask & (fold[i] == k)
            j = np.searchsorted(t, i[ref])
            cv.equal(t[j], i[ref])
            a = z[:, ref]
            coef = (a @ d[j]) / (16 + a**2 @ w[j])
            if mask.all():
                delta[3, ask] = z[3, ask] * coef[3]
                np.testing.assert_allclose(coef[3], coef[0], atol=1e-12)
            else:
                delta[:, ask] = z[:, ask] * coef[:, None]
            coeff.append(round(float(coef[0]), 6))
        bets.append(coeff)
    assert np.isfinite(delta).all()
    return delta, bets


def run():
    roster, orders, i, paid, z, aux = features()
    print(aux, flush=True)
    args = cv.b.load_manifest()
    x, y, g, ids = args
    cv.equal(ids, roster)
    cv.equal(g, orders)
    fold, final, _, hashes = sc.inputs(y, g, ids)
    parts = []
    bets = []
    scores = []
    for f, p in zip((fold % 6, fold), final[1:], strict=True):
        delta, b = estimates(args, f, i, paid, z)
        bets.append(b)
        new = np.where(delta == 0, p[i], expit(logit(p[i]) + delta))
        full = np.tile(p, (len(NAMES), 1))
        full[:, i] = new[: len(NAMES)]
        parts.append((p, full))
        hit = ((new >= 0.5) == y[i]).sum(1) - int(((p[i] >= 0.5) == y[i]).sum())
        ll = np.log(np.where(y[i], new / p[i], (1 - new) / (1 - p[i]))).sum(1)
        scores.append(np.stack((hit, ll)))
    avg = np.mean(scores, axis=0)
    null = avg[:, len(NAMES) :]
    tail = (1 + (null >= avg[:, 0:1]).sum(1)) / (DRAWS + 1)
    stats, ok = cv.up.sleep_propensity.assess(y, g, parts, NAMES)
    wrong = ~((final[1:] >= 0.5) == y).any(0)
    for j, name in enumerate(NAMES):
        r = stats[name]
        p = np.stack([v[j] for _, v in parts])
        good = (p >= 0.5) == y
        np.testing.assert_allclose(avg[:, j], [r["net"][0], r["log_gain"][0]], atol=0.00051)
        r.update(correct=good.sum(1).tolist(), common_rescued_both=int((wrong & good.all(0)).sum()))
        print(name, r["correct"], r["by_split_log_gain"])
    print("permutation", tail)
    out = dict(
        protocol="fd8fd3be",
        sources=hashes,
        auxiliary=aux,
        seed=SEED,
        draws=DRAWS,
        order=["net", "log_gain"],
        coeff_columns=["paid", "no_positive", "all"],
        coefficients=bets,
        results=stats,
        random_tail=tail.tolist(),
        random_quantiles=np.quantile(null, [0.025, 0.5, 0.975], axis=1).round(6).tolist(),
        advance=bool(ok and np.all(np.array(scores)[:, :, 0] > 0) and (tail < 0.05).all()),
        limits="Age direction motivated by exploratory sleep differences. Permutations modify only the new predictor. Splits share development outcomes. No test transport labels.",
    )
    (cv.REPORT / "order_sleep.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
