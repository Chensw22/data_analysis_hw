"""Compare passenger-bill densities by destination, then test the incremental outcome signal."""

from hashlib import sha256
from itertools import permutations
from scipy.optimize import brentq
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.bills_d14.fare_source import source
from experiments.local_d14 import booking3, fare_posterior, narrow_amount
from experiments.local_d14.roster_contrasts import CACHE, FEES, REPORT

DIGEST = "9af6b7589867d09101d9146839fe64440c29b034b99070b4b443e3ec5f4866e2"
SEED = 20270122
ROUTES = ("TRAPPIST-1e", "PSO J318.5-22", "55 Cancri e")
ARMS = ("main", "difference", "conditioned", "pooled")


def counts():
    path = CACHE / "port_tariffs.csv"
    if not path.exists():
        tariff = source().groupby(["pclass", "fare", "embarked"], dropna=False).size().rename("count")
        tariff.reset_index().to_csv(path, index=False, lineterminator="\n")
    assert sha256(path.read_bytes()).hexdigest() == DIGEST
    return pd.read_csv(path)


def likelihood(x, tbl, planet):
    earth = planet == "Earth"
    sub = tbl[tbl.pclass == (3 if earth else 2)]
    hist = sub.pivot(index="fare", columns="embarked", values="count").reindex(columns=list("SQC")).fillna(0)
    fare = 100 * hist.index.to_numpy()
    h = hist.to_numpy()
    assert h.sum() == sub["count"].sum()
    pool = h.sum(1) / h.sum()
    weights = np.column_stack((0.9 * h / h.sum(0) + 0.1 * pool[:, None], pool))
    np.testing.assert_allclose(weights.sum(0), 1)

    amounts = x[FEES].to_numpy(float)
    k = (amounts > 0).sum(1)
    cost = amounts.sum(1) + 0.5 * k
    i = np.flatnonzero(x.HomePlanet.eq(planet).fillna(False).to_numpy(bool) & (cost > 0))
    b = cost[i, None]
    sigma = np.sqrt(k[i, None] / 12 + 0.2**2)
    shifts = (
        [0.0221 * m + 0.11495 * level for m in (-1, 0, 1) for level in range(-2, 3)]
        if earth
        else [0.0078 * m - 0.0939 * level for m in (-1, 0, 1) for level in (0, 1)]
    )

    def mix(z, scale):
        return (np.exp(-0.5 * z * z) @ weights) / (np.sqrt(2 * np.pi) * scale)

    narrow = [mix((b - np.exp(r) * fare) / sigma, sigma) for r in shifts]
    broad = mix(np.log(b / fare) / 0.35, 0.35 * b)
    mass = np.stack([*narrow, broad], axis=2)
    rows = x.iloc[i]
    age = np.digitize(rows.Age.fillna(0), [1, 18, 25])
    registration = pd.get_dummies(rows[["Deck", "Destination"]].astype("string"), dummy_na=True, dtype=float)
    design = np.column_stack(
        [np.full(len(i), 4.0), registration, np.eye(4)[age], rows.BookingSize.to_numpy() > 1]
    )
    route = pd.Categorical(rows.Destination, categories=ROUTES).codes
    return i, mass, design, route


def crossfit(x, g):
    table = counts()
    orders, lookup = np.unique(g, return_inverse=True)
    fold = (np.random.default_rng(SEED).permutation(len(orders)) % 4)[lookup]
    eligible = np.zeros(len(g), bool)
    scores = {}
    all_pool = []
    all_cond = []
    for planet in ("Earth", "Mars"):
        i, mass, a, route = likelihood(x, table, planet)
        eligible[i] = True

        def assess(mapping):
            selected = np.array([*mapping, 3])[route]
            z = np.zeros((len(g), mass.shape[-1]))
            ll = np.zeros(len(i))
            data = (i, mass[np.arange(len(i)), selected], a, len(g))
            for j in range(4):
                t = i[fold[i] != j]
                held = fold[i] == j
                q = i[held]
                assert not np.intersect1d(g[t], g[q]).size
                value, log_density = fare_posterior.features(data, t, with_log_density=True)
                z[q] = value[q]
                ll[held] = log_density[held]
            return z, ll

        pool, ll = assess([3] * 3)
        all_pool.append(pool)
        record = scores[planet] = dict(rows=len(i), pooled_log_density=float(ll.sum()), gain_by_fold={})
        for order in permutations(range(3)):
            label = "".join("SQC"[k] for k in order)
            cond, v = assess(order)
            if label == "SQC":
                all_cond.append(cond)
                record["gain_by_route"] = {
                    name: dict(bills=int((route == k).sum()), gain=float((v - ll)[route == k].sum()))
                    for k, name in enumerate(("missing", *ROUTES), start=-1)
                }
            record["gain_by_fold"][label] = np.bincount(fold[i], weights=v - ll).round(6).tolist()
        print(planet, len(i), {k: round(sum(v), 2) for k, v in record["gain_by_fold"].items()}, flush=True)
    return eligible, np.column_stack(all_pool), np.column_stack(all_cond), scores


def shared(x, g):
    orders, lookup = np.unique(g, return_inverse=True)
    fold = (np.random.default_rng(SEED).permutation(len(orders)) % 4)[lookup]
    scores = {}
    gain = np.zeros((len(g), 2))
    fixed = np.zeros_like(gain)
    changes = []
    table = counts()
    for col, planet in enumerate(("Earth", "Mars")):
        i, mass, a, route = likelihood(x, table, planet)
        pool = mass[:, 3]
        # Remove the initial ten percent of pooled frequencies.
        change = (mass[np.arange(len(i)), route] - pool) / 0.9
        z = np.zeros((len(g), pool.shape[1]))
        rows = scores[planet] = []
        for k in range(4):
            train = fold[i] != k
            prior = fare_posterior.fit_prior((i, pool, a, len(g)), i[train])
            joint_pool = prior * pool
            density = joint_pool.sum(1)
            slope = (prior * change).sum(1) / density
            weights = []
            for j in range(3):
                d = slope[train & (route == j)]

                def score(lam):
                    return np.sum(d / (1 + lam * d))

                w = 0 if score(0) <= 0 else 1 if score(1) >= 0 else brentq(score, 0, 1)
                weights.append(w)
            b = np.array([*weights, 0])[route]
            q = i[~train]
            fixed[q, col] = np.log1p(0.9 * slope[~train])
            gain[q, col] = np.log1p((b * slope)[~train])
            joint = prior * (pool + change * b[:, None])
            posterior = joint_pool / density[:, None]
            z[q] = (joint / joint.sum(1, keepdims=True) - posterior)[~train]
            rows.append(
                dict(weights=weights, gain=float(gain[q, col].sum()), fixed=float(fixed[q, col].sum()))
            )
        changes.append(z)
        print(
            planet,
            "common prior",
            round(sum(r["gain"] for r in rows), 3),
            round(sum(r["fixed"] for r in rows), 3),
            flush=True,
        )
    return (gain, np.column_stack(changes), fixed), scores


def confirm(x, y, g, ids, eligible):
    fields, info = shared(x, g)
    ok = eligible & x.Destination.isin(ROUTES).to_numpy()
    assert all(np.isfinite(z).all() and not z[~ok].any() for z in fields)
    arms = ("main", "posterior", "fixed")

    def predict(t, q, labels, teacher):
        return [narrow_amount.fit((z, None), ok, t, labels, teacher, q, False) for z in fields]

    panels = narrow_amount.evaluate(x, y, g, ids, ok, arms, predict)
    for key, panel in panels.items():
        if key != "test":
            del panel["coefficients"]
    return dict(protocol="963b5e95", amount=info, arms=arms, panels=panels)


def run():
    x, y, g, ids = booking3.load_manifest()
    assert "Transported" not in x
    eligible, pool, cond, scores = crossfit(x, g)
    diff = cond - pool

    def predict(t, q, labels, teacher):
        return [
            narrow_amount.fit((d, pool), eligible, t, labels, teacher, q, project)
            for d, project in ((diff, True), (diff, False), (cond, False), (pool, False))
        ]

    result = dict(
        protocol="486c54c5",
        reference="59849904",
        tariffs_sha256=DIGEST,
        limits="Amounts informed the choice of port mapping. Outcome panels reuse orders.",
        seed=SEED,
        amount=scores,
        arms=ARMS,
        panels=narrow_amount.evaluate(x, y, g, ids, eligible, ARMS, predict),
    )
    result["shared"] = confirm(x, y, g, ids, eligible)
    (REPORT / "port_lattice.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
