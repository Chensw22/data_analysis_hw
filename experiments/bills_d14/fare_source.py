"""Are historical fare frequencies useful after observing the service bill?

Compare same-class tariff alignment against displaced amounts, using only
historical ticket and demographic fields. Public data dictionary:
https://hbiostat.org/data/repo/ctitanic3
"""

import hashlib
from io import BytesIO
import json
import numpy as np
import pandas as pd
import requests
from threadpoolctl import threadpool_limits

from experiments.exposure_d14.run import run
from experiments.exposure_d14.offsets import fit
from experiments.lightpfn_d02.run import load_manifest
from experiments.zone_d14.run import FEES
from experiments.local_d14.evaluate import ART

URL = "https://hbiostat.org/data/repo/titanic3.csv"
DIGEST = "db6df9666818c69a753cd85d743e01502c8518b00579b6aada0d4fc5a66ccb9d"
OUT = ART / "fare_source_d14"


def source():
    content = requests.get(URL, timeout=30)
    content.raise_for_status()
    assert hashlib.sha256(content.content).hexdigest() == DIGEST
    f = pd.read_csv(
        BytesIO(content.content), usecols=["pclass", "fare", "ticket", "age", "sibsp", "parch", "embarked"]
    )
    f["party"] = f.ticket.map(f.ticket.value_counts())
    assert len(f) == 1309
    return f[f.fare > 0]


def fare_profiles(people, total, age, size):
    fare = 100 * people.fare.to_numpy()
    mix = np.c_[
        np.log(people.party.to_numpy()),
        np.log1p(people.parch + people.sibsp),
        people.age.fillna(30).to_numpy() / 40.0,
        pd.get_dummies(people.embarked, dtype=float),
    ]
    features = {}
    counts = {}
    # Under continuous allocations rounded down, the sum of positive
    # amounts plus half the count estimates the original budget.
    for shift in [0, 16, -16]:
        gap = total[:, None] + shift - fare[None, :]
        close = np.exp(-0.5 * (gap / 0.65) ** 2)
        broad = np.exp(-0.5 * (gap / 25.0) ** 2)
        exact = close.sum(1)
        general = broad.sum(1)
        counts[shift] = int((abs(gap).min(1) <= 1.25).sum())
        smoothed = (broad @ mix + 5 * mix.mean(0)) / (general[:, None] + 5)
        posterior = (close @ mix + smoothed) / (exact[:, None] + 1)
        evidence = np.log1p(exact) - np.log1p(general * (0.65 / 25.0))
        concentration = exact / (1 + exact)
        features[shift] = np.c_[
            concentration,
            evidence,
            0.4 * np.log1p(general),
            posterior - smoothed,
            concentration * (posterior[:, 0] - np.log(size)),
            concentration * (posterior[:, 2] - age / 40.0),
        ]
    return features, counts


def encode(ids, g):
    x, y, group, roster = load_manifest()
    np.testing.assert_array_equal(ids, roster)
    np.testing.assert_array_equal(g, group)
    people = source()
    costs = x[FEES].to_numpy(float)
    budget = costs.sum(1) + 0.5 * (costs > 0).sum(1)
    size = np.bincount(g)[g]
    age = x.Age.fillna(28).to_numpy()
    use = (budget > 0) & x.HomePlanet.notna().to_numpy()
    costs = np.nan_to_num(costs)
    shares = costs / (1 + costs.sum(1)[:, None])
    area = pd.get_dummies(x.Deck + x.Side, dummy_na=True, dtype=float).to_numpy()
    demo = pd.get_dummies(x[["HomePlanet", "Destination", "VIP"]], dummy_na=True, dtype=float).to_numpy()
    basis = np.c_[np.ones(len(g)), 0.4 * area, 0.55 * demo, age / 50, 0.3 * np.log(size), 0.5 * (size == 1)]
    spending = np.c_[
        0.34 * np.log1p(costs), 0.25 * (costs > 0), 0.55 * shares, 0.3 * np.tanh((costs - 350) / 150)
    ]
    origin = pd.get_dummies(x.HomePlanet, dtype=float).to_numpy()
    control = np.c_[basis, spending, (0.33 * origin[:, :, None] * spending[:, None, :]).reshape(len(g), -1)]
    signals = {}
    info = {}
    for label, h in enumerate(("Europa", "Mars", "Earth"), 1):
        q = np.flatnonzero(use & x.HomePlanet.eq(h).fillna(False).to_numpy(bool))
        effects, counts = fare_profiles(people[people.pclass == label], budget[q], age[q], size[q])
        info[h] = dict(rows=len(q), within_1_25=counts)
        for shift, w in effects.items():
            signals.setdefault(shift, np.zeros((len(g), w.shape[1])))[q] = w
    OUT.mkdir(exist_ok=True)
    (OUT / "alignment.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)
    return (control, signals, origin, shares), use


def corrections(design, use, y, t, q, p):
    controls, signals, origin, shares = design
    train = t[use[t]]
    recipient = use[q]
    a = np.r_[train, q[recipient]]
    truth = y[train].astype(float)
    base = fit(controls[a], truth)
    results = {}
    for shift, w in signals.items():
        h = w[a]
        context = (h[:, :, None] * origin[a, None, :]).reshape(len(a), -1)
        service = (h[:, :2, None] * shares[a, None, :]).reshape(len(a), -1)
        profile = np.c_[controls[a], 0.32 * h, 0.22 * context]
        for label, features in [("tariff", profile), ("tariff_mix", np.c_[profile, 0.45 * service])]:
            d = np.zeros(len(q))
            d[recipient] = 0.5 * (fit(features, truth) - base)
            results[f"{label}_{shift}"] = d
    return results


if __name__ == "__main__":
    with threadpool_limits(1):
        run(encode, corrections, OUT)
