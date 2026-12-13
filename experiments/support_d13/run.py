"""Use training discrepancies in several neighborhoods to calibrate a held query.
All readout learning is cross-fit among disjoint bookings inside an outer held set.
The full test readout pools the resulting out-of-fold examples, excluding alternate.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from scored_partner_incumbent import load
from scored_category_incumbent import load as production
from experiments.receipt_index_directions_d05.run import get_rows, teacher, FEES


def raw(ids):
    df = pd.concat(
        [pd.read_csv(ROOT / "data/official" / f"{k}.csv") for k in ("train", "test")],
        ignore_index=True,
    )
    np.testing.assert_array_equal(df.PassengerId, ids)
    b = ids.astype("U4")
    size = pd.Series(b).groupby(b).transform("size").to_numpy()
    cab = df.Cabin.str.split("/", expand=True)

    def cat(x):
        return pd.get_dummies(x.fillna("?")).to_numpy(float)

    age = df.Age.fillna(27).to_numpy()
    fee = df[FEES].fillna(0).to_numpy()
    home = cat(df.HomePlanet)
    geo = np.c_[
        cat(cab[0]),
        cat(cab[2]),
        b.astype(float) / 1900,
        cab[1].fillna("600").to_numpy(float) / 350,
    ]
    demo = np.c_[
        home,
        cat(df.Destination) * 0.56,
        cat(df.CryoSleep.astype(str)),
        cat(df.VIP.astype(str)) * 0.35,
        age / 28,
        np.sqrt(size) * 0.45,
    ]
    basket = np.c_[np.log1p(fee) * 0.25, (fee > 0) * 0.45, np.log1p(fee.sum(1)) * 0.48]
    return dict(
        raw=np.c_[geo * 0.6, demo, basket],
        receipt=np.c_[home, basket],
        spatial=np.c_[geo, home, demo * 0.3],
        demographic=demo,
    )


def features(tag, ids, y, data):
    t, q = get_rows(tag)
    assert not np.intersect1d(ids[t].astype("U4"), ids[q].astype("U4")).size
    values, _ = teacher(tag, ids, t, q)
    p = values[: len(t)]
    query = values[len(t) :]
    if tag.startswith("alt"):
        with np.load(
            ROOT
            / "artifacts"
            / "independent_booking_partition_d05"
            / f"fold{tag[3:]}.npz"
        ) as z:
            emb = z["coordinates"]
    else:
        with np.load(
            ROOT
            / "artifacts"
            / "tabicl_hierarchical_regions_d04"
            / f"{tag}_geometry.npz"
        ) as z:
            emb = z["coords"]
    eta = logit(np.clip(values, 0.01, 0.99))
    emb = emb / np.linalg.norm(emb[: len(t)].std(0))
    raw = data["raw"][np.r_[t, q]]
    raw = raw / np.linalg.norm(raw[: len(t)].std(0))
    all_views = {name: data[name][np.r_[t, q]] for name in ("spatial", "demographic")}
    all_views.update(tab=emb, joint=np.c_[emb, raw], risk=np.c_[emb, raw, eta * 0.65])
    x = {}
    for name, v in all_views.items():
        nei = []
        for chunk in np.array_split(v[len(t) :], max(1, len(q) // 180)):
            d = cdist(chunk, v[: len(t)], "sqeuclidean")
            ix = np.argpartition(d, 80, axis=1)[:, :80]
            ix = np.take_along_axis(
                ix, np.take_along_axis(d, ix, axis=1).argsort(1), axis=1
            )
            nei.append(ix)
        index = np.concatenate(nei)
        votes = y[t][index]
        prior = p[index]
        surprises = votes - prior
        align = 1 - np.abs(query[:, None] - prior)
        for start, k in [(0, 8), (8, 32), (32, 80)]:
            sl = slice(start, k)
            scale = np.sqrt(k - start)
            for typ, feat in [
                ("res", surprises),
                ("match", surprises * (align - 0.8) * 4),
                ("trend", prior - query[:, None]),
            ]:
                x[f"{name}_{typ}_{k}"] = feat[:, sl].sum(1) / scale
    a = np.column_stack(list(x.values()))
    return q, a, list(x)


def fit(x, p, y, ridge, weight):
    eta = logit(np.clip(p, 1e-7, 1 - 1e-7))
    w = (4 * p * (1 - p)) ** weight

    def loss(beta):
        z = eta + x @ beta
        return np.sum(w * (np.logaddexp(0, z) - y * z)) + 0.5 * ridge * (
            beta @ beta
        ), x.T @ (w * (expit(z) - y)) + ridge * beta

    res = minimize(loss, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    assert res.success
    return res.x


def stats(y, b, a):
    x = (b >= 0.5) == y
    z = (a >= 0.5) == y
    delta = np.mean((a - y) ** 2 - (b - y) ** 2)
    return (
        int((~x & z).sum()),
        int((x & ~z).sum()),
        int(z.sum() - x.sum()),
        round(1e5 * delta, 2),
    )


def forecast(
    key, ids, y, p, a, best, known, late, sessions, names, gate, views, weight, penalty
):
    """Held assessment uses independent booking-ID quarters within each outer query.
    The readout for test uses only primary held bookings with known labels.
    """
    n = len(y)
    cols = [i for i, s in enumerate(names) if s.split("_")[0] in views]
    group = ids.astype("U4").astype(int)
    held = {}
    for part, base in [("fold", p), ("alt", a)]:
        scores = []
        deltas = np.full(n, np.nan)
        for k in range(5):
            q, f = sessions[f"{part}{k}"]
            f = f[:, cols]
            for j in range(4):
                ask = group[q] % 4 == j
                t = ~ask
                assert not np.intersect1d(group[q[t]], group[q[ask]]).size
                beta = fit(f[t], base[q[t]], y[q[t]], penalty * len(q) / 1800, weight)
                deltas[q[ask]] = (f[ask] @ beta) * gate[q[ask]]
            scores.append(stats(y[q], base[q], expit(logit(base[q]) + deltas[q]))[:3])
        valid = np.where(np.isfinite(deltas))[0]
        assert len(valid) == (len(y) if part == "alt" else known.sum())
        held[part] = expit(logit(base[:n]) + deltas)
        m = stats(y[valid], base[valid], held[part][valid])
        print(
            key,
            part,
            m,
            scores,
            "late",
            stats(y[late], base[:n][late], held[part][late]),
            flush=True,
        )
    q = np.concatenate([sessions[f"fold{k}"][0] for k in range(5)])
    f = np.concatenate([sessions[f"fold{k}"][1] for k in range(5)])[:, cols]
    beta = fit(f, p[q], y[q], penalty * len(q) / 1350, weight)
    t, fg = sessions["full"]
    np.testing.assert_array_equal(t, np.arange(n, len(ids)))
    assert not np.intersect1d(group[q], group[t]).size
    x = fg[:, cols]
    change = (x @ beta) * gate[t]
    final = expit(logit(best[t]) + change)
    print(key, "test", np.sum((best[t] >= 0.5) != (final >= 0.5)), flush=True)
    # A standard increment packet, plus fitted coefficients and held probabilities.
    packet = dict(
        ids=ids[t],
        recipe="increment",
        weight=1.0,
        parent=best[t],
        old=np.full(len(t), 0.5),
        new=expit(change),
        p=final,
        x=x,
        beta=beta,
        gate=gate[t],
        fields=np.array(names)[cols],
        held_ids=ids[:n],
        held=held["fold"],
        alternate=held["alt"],
    )
    path = OUT / (key + ".npz")
    np.savez_compressed(path, **packet)
    with np.load(path) as z:
        np.testing.assert_allclose(
            expit(logit(z["parent"]) + (z["x"] @ z["beta"]) * z["gate"]),
            z["p"],
            atol=1e-12,
            rtol=0,
        )
        np.testing.assert_array_equal(
            expit(logit(z["parent"]) + logit(z["new"])) >= 0.5, z["p"] >= 0.5
        )


def main():
    ids, y, p, known, late = load()
    _, _, a, _, _ = load(True)
    _, _, best, _, _ = production()
    data = raw(ids)
    sessions = {}
    for tag in [f"{part}{k}" for part in ("fold", "alt") for k in range(5)] + ["full"]:
        q, f, names = features(tag, ids, y, data)
        sessions[tag] = (q, f)
    df = pd.concat(
        [pd.read_csv(ROOT / "data/official" / f"{k}.csv") for k in ("train", "test")],
        ignore_index=True,
    )
    zero = df[FEES].sum(axis=1).to_numpy() == 0
    earth = df.HomePlanet.eq("Earth").to_numpy()
    args = (ids, y, p, a, best, known, late, sessions, names)
    forecast("zero", *args, zero, ("spatial", "demographic"), 0, 24)
    forecast("earth", *args, earth, ("tab", "joint", "risk"), 2, 80)


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
