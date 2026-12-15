"""Learn group-specific log-odds shifts from nested out-of-booking predictions."""

import json
from itertools import combinations
import numpy as np
from scipy.special import logit, expit, softmax, logsumexp
from threadpoolctl import threadpool_limits
from experiments.local_d15.track_probit import cv, ct, lin, sc

PROTOCOL = "ae071da4"
NAMES = ("averaged", "single", "large")
SHIFTS = np.array([0.0, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0])
PRIOR = np.array([0.90, 0.03, 0.03, 0.015, 0.015, 0.005, 0.005])
ALL = tuple(c for k in (1, 2, 3) for c in combinations(range(18), k))
DEPTH = np.array([0, *map(len, ALL)])


def fields(x, g, ids):
    assert "Transported" not in x
    fees = x[lin.FEES].to_numpy(float)
    a = np.nan_to_num(fees)
    total = a.sum(1)

    def other(z):
        return np.bincount(g, weights=z)[g] > z

    def bins(s, cuts):
        v = s.to_numpy(float)
        return np.where(np.isfinite(v), np.digitize(v, cuts), -1)

    raw = {
        k: x[k].fillna("?").to_numpy()
        for k in ("HomePlanet", "Destination", "Deck", "Side", "CryoSleep", "VIP")
    }
    raw.update(
        cabin=bins(x.CabinNumber, [500, 800, 950, 1100, 1500]),
        age=bins(x.Age, [5, 13, 18, 25, 45]),
        size=np.minimum(3, np.bincount(g)[g]),
        first=np.char.endswith(np.asarray(ids, dtype=str), "_01"),
        peer_sleep=other(raw["CryoSleep"] == "True"),
        peer_paid=other(total > 0),
        bill=np.digitize(total, [1, 500, 1000, 2000]),
        largest=np.where(total > 0, a.argmax(1), -1),
        contrast=np.digitize(a @ [-5, 2, 2, -10, -10], [-5000, -1000, 0, 1, 1000]),
        positive=(a > 0).sum(1),
        missing=np.isnan(fees).any(1),
    )
    assert len(raw) == 17
    return np.array([np.unique(v, return_inverse=True)[1] for v in raw.values()]), [*raw, "probability"]


def conditional(tab, n, score, query):
    size = int(tab.max()) + 1
    ll = np.stack([np.bincount(tab[:n], weights=s, minlength=size) for s in score], axis=1)

    def posterior(values, prior, prob):
        joint = values + np.log(prior)
        norm = logsumexp(joint, axis=1)
        weights = np.exp(joint - norm[:, None])
        return norm.sum(), np.einsum("ij,ij->i", weights[tab[n:]], prob)

    return (posterior(ll, PRIOR, query), posterior(ll[:, [0, 5, 6]], [0.9, 0.05, 0.05], query[:, [0, 5, 6]]))


def average(X, p, labels, q, names):
    n = len(p)
    z = np.vstack([X, np.digitize(np.r_[p, q], [0.3, 0.5, 0.7])])
    dims = z.max(1) + 1
    # Log likelihood ratios against leaving the original probability unchanged.
    sign = 2.0 * labels - 1.0
    base = logit(p)
    score = np.logaddexp(0, -sign * base) - np.logaddexp(0, -sign * (base + SHIFTS[:, None]))
    query = expit(logit(q)[:, None] + SHIFTS)
    pred = np.empty((2, len(ALL) + 1, len(q)))
    evidence = np.zeros((2, len(ALL) + 1))
    pred[:, 0] = q
    for j, cols in enumerate(ALL, 1):
        t = list(cols)
        tab = np.ravel_multi_index(z[t], dims[t])
        for arm, (ev, out) in enumerate(conditional(tab, n, score, query)):
            evidence[arm, j] = ev
            pred[arm, j] = out
    result = []
    summary = []
    for arm, limit in [(0, 3), (0, 1), (1, 3)]:
        keep = DEPTH <= limit
        d = DEPTH[keep]
        prior = np.where(d == 0, 0.5, 0.5 / limit / np.bincount(d)[d])
        assert abs(prior.sum() - 1) < 1.0e-12
        mass = softmax(evidence[arm, keep] + np.log(prior))
        result.append(mass @ pred[arm, keep])
        top = mass[1:].argmax()
        summary.append(
            dict(
                by_depth=np.bincount(d, weights=mass).round(6).tolist(),
                top=[names[k] for k in ALL[top]],
                weight=round(float(mass[1 + top]), 6),
            )
        )
    return np.stack(result), summary


def panel(X, names, g, y, f, final, count):
    stage = 1 if count == 6 else 2
    pred = np.full((len(NAMES), len(y)), np.nan)
    info = []
    for k in range(count):
        q = np.flatnonzero(f % count == k)
        t = np.flatnonzero((f % 3 == k % 3) & (f % count != k))
        assert not np.intersect1d(g[t], g[q]).size
        level = (f[t] % 6 == k % 6).astype(int)
        for j in np.unique(level):
            bank = np.flatnonzero(f % (3 << j) != k % (3 << j))
            assert j < stage and not np.intersect1d(g[bank], g[np.r_[q, t[level == j]]]).size
        pred[:, q], details = average(X[:, np.r_[t, q]], final[level, t], y[t], final[stage, q], names)
        info.append(details)
    assert ((pred > 0) & (pred < 1)).all()
    print(count, ((pred >= 0.5) == y).sum(1), flush=True)
    return (final[stage], pred), info


def run():
    x, y, g, ids = cv.b.load_manifest()
    f, final, _, hashes = sc.inputs(y, g, ids)
    X, names = fields(x, g, ids)
    assert len(ALL) == 987
    parts, info = zip(*(panel(X, names, g, y, f, final, m) for m in (6, 12)), strict=True)
    paid = x.TotalPaid.fillna(0).to_numpy(float)[: len(y)] > 0
    stats, ok = ct.summarize(y, g, final, parts, paid, NAMES)
    for j, name in enumerate(NAMES):
        tails = []
        for p, a in parts:
            keep = (p <= 0.3) | (p >= 0.7)
            before = (p >= 0.5) == y
            after = (a[j] >= 0.5) == y
            tails.append(
                dict(
                    n=int(keep.sum()),
                    wrong=int((keep & ~before).sum()),
                    flips=int((keep & (before != after)).sum()),
                    net=int(keep @ (after.astype(int) - before)),
                    max_change=float(abs(a[j] - p)[keep].max()),
                )
            )
        stats[name]["tails"] = tails
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        fields=names,
        models=NAMES,
        tables=len(ALL),
        counts=[6, 12],
        weights=info,
        results=stats,
        advance=bool(ok),
        limits="Calibrators and the query are both excluded from the corresponding base fit. Likelihood weights assume conditional independence. Two development panels share outcomes.",
    )
    (cv.REPORT / "stratum_average.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
