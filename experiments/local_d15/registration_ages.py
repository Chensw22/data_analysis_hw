"""Find age intervals that predict observable registration fields in the other manifest."""

import json
import numpy as np
import pandas as pd
from scipy.special import gammaln
from threadpoolctl import threadpool_limits
from experiments.local_d15.child_sleep import REPORT
from experiments.local_d14.roster_contrasts import ROOT, FEES

PROTOCOL = "604735f4"
BASIC = [1, 5, 13, 18, 25]
OLD = BASIC + list(range(30, 80, 5))
NAMES = ("learned", "basic", "old", "integer", "flat")


def data():
    cols = ["PassengerId", "Age", "HomePlanet", "Destination", "CryoSleep", "VIP", "Cabin", *FEES]
    x = pd.concat(
        [
            pd.read_csv(ROOT / "data/official" / (key + ".csv"), usecols=cols).assign(source=key)
            for key in ("train", "test")
        ],
        ignore_index=True,
    )
    assert "Transported" not in x
    g = x.PassengerId.str[:4].astype(int).to_numpy()
    age = x.Age.fillna(-1).to_numpy(int)
    np.testing.assert_array_equal(age, x.Age.fillna(-1).to_numpy())
    assert age.max() == 79
    child = (age >= 0) & (age < 13)
    fees = np.nan_to_num(x[FEES].to_numpy(float))
    pos = x.PassengerId.str[-2:].astype(int).to_numpy()
    raw = {k: x[k].astype("string").fillna("?").to_numpy() for k in cols[2:6]}
    raw.update(
        deck=x.Cabin.str[0].fillna("?").to_numpy(),
        side=x.Cabin.str[-1].fillna("?").to_numpy(),
        member=np.bincount(g)[g] * 10 + pos,
        other_child=np.bincount(g, weights=child)[g] > child,
        total=np.digitize(fees.sum(1), [1, 500, 1000, 2000]),
        largest=np.where(fees.sum(1) > 0, 1 + np.argmax(fees, 1), 0),
    )
    return age, g, x.source.to_numpy(), {k: np.unique(v, return_inverse=True)[1] for k, v in raw.items()}


def counts(age, t, fields):
    tables = []
    for v in fields.values():
        c = np.zeros((80, int(v.max()) + 1), int)
        np.add.at(c, (age[t], v[t]), 1)
        a = c.sum(0) + 0.5
        tables.append((np.vstack([np.zeros(len(a), int), c.cumsum(0)]), 16 * a / a.sum()))
    return tables


def segments(tables):
    start, end = np.triu_indices(81, 1)
    cost = np.zeros((81, 81))
    for F, a in tables:
        c = F[end] - F[start]
        term = gammaln(a.sum()) - gammaln(a.sum() + c.sum(1)) + (gammaln(a + c) - gammaln(a)).sum(1)
        cost[start, end] += term / 3.0
    best = np.zeros(81)
    back = np.zeros(81, int)
    for u in range(1, 81):
        scores = best[:u] + cost[:u, u]
        scores[1:] -= np.log(9.0)
        back[u] = np.argmax(scores)
        best[u] = scores[back[u]]
    cuts = []
    j = back[80]
    while j:
        cuts.append(int(j))
        j = back[j]
    return cuts[::-1]


def predict(age, fields, tables, q, cuts):
    edges = np.r_[0, np.array(cuts, int), 80]
    index = np.digitize(age[q], cuts)
    logs = []
    hits = []
    for v, (F, a) in zip(fields.values(), tables, strict=True):
        freq = np.diff(F[edges], axis=0) + a
        p = freq / freq.sum(1, keepdims=True)
        logs.append(np.log(p[index, v[q]]))
        hits.append(p.argmax(1)[index] == v[q])
    return np.stack(logs), np.stack(hits)


def score(groups, ll, hit):
    gain = ll - ll[2]
    _, ids = np.unique(groups, return_inverse=True)
    sums = np.stack([np.bincount(ids, weights=v) for v in gain.sum(1)], axis=1)
    rng = np.random.default_rng(20270322)
    draws = []
    for _ in range(50):
        sample = rng.integers(len(sums), size=(100, len(sums)))
        draws.append(sums[sample].sum(1))
    interval = np.quantile(np.vstack(draws), [0.025, 0.975], axis=0)
    return dict(
        n=len(groups),
        orders=len(sums),
        correct=hit.sum((1, 2)).tolist(),
        log_gain=np.c_[sums.sum(0), interval.T].round(4).tolist(),
        by_field=gain.sum(2).round(4).tolist(),
    )


def run():
    age, g, source, fields = data()
    results = []
    assert not np.intersect1d(g[source == "test"], g[source == "train"]).size
    for name in ("train", "test"):
        t = np.flatnonzero((source != name) & (age >= 0))
        q = np.flatnonzero((source == name) & (age >= 0))
        tables = counts(age, t, fields)
        cuts = segments(tables)
        L, H = map(
            np.stack,
            zip(
                *(predict(age, fields, tables, q, c) for c in [cuts, BASIC, OLD, list(range(1, 80)), []]),
                strict=True,
            ),
        )
        result = dict(held=name, cuts=cuts)
        for tag, keep in [("all", age[q] >= 0), ("adult25", age[q] >= 25)]:
            result[tag] = score(g[q][keep], L[:, :, keep], H[:, :, keep])
            print(name, tag, cuts, result[tag]["log_gain"], flush=True)
        results.append(result)
    a, b = results
    if a["cuts"] == b["cuts"] and min(z["all"]["log_gain"][0][0] for z in results) > 0:
        selected = a["cuts"]
    elif (
        min(z["all"]["log_gain"][1][0] for z in results) > 0
        and max(z["all"]["log_gain"][1][1] for z in results) > 0
    ):
        selected = BASIC
    else:
        selected = None
    report = dict(
        protocol=PROTOCOL,
        fields=list(fields),
        models=NAMES,
        reference=OLD,
        results=results,
        selected=selected,
        limits="These are sums of field-wise predictive scores, not a joint distribution. Neither direction uses transport outcomes.",
    )
    (REPORT / "registration_ages.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
