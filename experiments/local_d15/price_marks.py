"""Check cross-manifest associations with price posteriors, without reading any transport labels."""

import json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from experiments.local_d14 import deck_regional as dr
from experiments.local_d15 import joint_fares as jf

PROTOCOL = "21a42530"
NAMES = ("given", "fragments", "suffix", "surname", "age", "role")
COUNT = 1999


def indicator(values, valid=None):
    if valid is None:
        valid = np.ones(len(values), bool)
    code = np.unique(values, return_inverse=True)[1]
    return csr_matrix((valid.astype(float), (np.arange(len(code)), code)))


def inputs():
    data = [
        pd.read_csv(
            jf.ROOT / f"data/official/{s}.csv",
            usecols=["PassengerId", "Name", "Age", "HomePlanet", "Destination"],
        )
        for s in ("train", "test")
    ]
    frame = pd.concat(data, ignore_index=True)
    assert "Transported" not in frame
    ids = frame.PassengerId.to_numpy(str)
    g = frame.PassengerId.str[:4].astype(int).to_numpy()
    size = np.bincount(g)[g]
    role = 10 * size + frame.PassengerId.str[-2:].astype(int).to_numpy()
    test = np.arange(len(g)) >= len(data[0])
    assert not np.intersect1d(g[~test], g[test]).size
    words = frame.Name.fillna("").str.lower().str.split()
    first = words.str[0].fillna("").to_numpy(str)
    family = words.str[-1].fillna("").to_numpy(str)
    suffix = np.asarray([w[-2:] for w in first])
    gram = CountVectorizer(analyzer="char", ngram_range=(2, 4), lowercase=False)
    X = normalize(gram.fit_transform([f"^{w}$" if w else "" for w in first]))
    age = frame.Age.fillna(-1).to_numpy(int)
    marks = [
        indicator(first, first != ""),
        X,
        indicator(suffix, first != ""),
        indicator(family, family != ""),
        indicator(age, age >= 0),
        indicator(role),
    ]
    assert dr.sha256(dr.PATH) == json.loads((dr.REPORT / "deck_regional.json").read_text())["sha256"]
    with np.load(dr.PATH) as z:
        np.testing.assert_array_equal(z["ids"], ids)
        rates = z["columns"] ** 2
    active = np.isfinite(rates).all(1)
    assert (rates[active] > 0).all() and (rates[active] < 1).all()
    assert not frame.loc[active, ["HomePlanet", "Age", "Destination"]].isna().any().any()
    strata = (
        pd.DataFrame(
            dict(
                home=frame.HomePlanet,
                solo=size == 1,
                band=np.digitize(age, [18, 25]),
                route=frame.Destination,
            )
        )
        .groupby(["home", "solo", "band", "route"], dropna=False)
        .ngroup()
        .to_numpy()
    )
    earth = active & frame.HomePlanet.eq("Earth").fillna(False).to_numpy(bool)
    mars = active & frame.HomePlanet.eq("Mars").fillna(False).to_numpy(bool)
    assert (earth.sum(), mars.sum(), active.sum()) == (3580, 1218, 4798)
    return g, test, rates, strata, marks, dict(Earth=earth, Mars=mars, Earth_solo=earth & (size == 1))


def side(g, strata, rates, rows):
    cell = indicator(strata[rows])
    mean = cell.multiply(1 / np.asarray(cell.sum(0))).T.tocsr()
    residual = rates[rows] - cell @ (mean @ rates[rows])
    np.testing.assert_allclose(cell.T @ residual, 0, atol=1e-10)
    orders, idx = np.unique(g[rows], return_inverse=True)
    pooling = csr_matrix((np.ones(len(rows)), (idx, np.arange(len(rows)))))
    return orders, pooling, cell @ mean, residual


def run():
    g, test, rates, strata, marks, subsets = inputs()
    rng = np.random.default_rng(20270327)
    sign = rng.choice(np.array([-1, 1], dtype=np.int8), size=(g.max() + 1, COUNT))
    maximum = np.zeros(COUNT)
    summary = {}
    for name, active in subsets.items():
        left, right = [np.flatnonzero(active & (test == b)) for b in (False, True)]
        a, G, A, r = side(g, strata, rates, left)
        b, H, B, s = side(g, strata, rates, right)
        rand = sign[a].astype(float), sign[b].astype(float)
        stats = {}
        for k, mark in zip(NAMES, marks, strict=True):
            earlier, later = mark[left], mark[right]
            kernel = (earlier @ later.T).toarray()
            ties = int((kernel > 0).sum())
            kernel -= A @ kernel
            kernel -= (B @ kernel.T).T
            # A constant role inside an all-solo group has exactly zero centered similarity.
            if np.max(abs(kernel)) < 1e-12:
                kernel[:] = 0
            result = []
            for j in (0, 1):
                matrix = G @ (kernel * r[:, j, None] * s[:, j])
                matrix = (H @ matrix.T).T
                # Equivalent multiplication in feature space without explicitly constructing passenger pairs.
                direct = (earlier.T @ r[:, j]) @ (later.T @ s[:, j])
                np.testing.assert_allclose(matrix.sum(), direct, rtol=1e-10, atol=1e-9)
                norm = np.linalg.norm(matrix)
                result.append(float(direct / norm) if norm else 0.0)
            if norm:
                sim = np.sum(rand[0] * (matrix @ rand[1]), axis=0) / norm
                maximum = np.maximum(sim, maximum)
                p = float((1 + np.sum(sim >= result[1])) / (COUNT + 1))
            else:
                p = 1.0
            stats[k] = dict(pairs=ties, prior=result[0], posterior=result[1], raw=p)
        summary[name] = dict(rows=[len(left), len(right)], orders=[len(a), len(b)], statistics=stats)
    keep = []
    for name, d in summary.items():
        for k, v in d["statistics"].items():
            v["adjusted"] = float((1 + np.sum(maximum >= v["posterior"])) / (COUNT + 1))
            if v["prior"] > 0 and v["adjusted"] <= 0.05:
                keep.append([name, k])
            print(name, k, round(v["prior"], 3), round(v["posterior"], 3), v["adjusted"], flush=True)
    report = dict(
        protocol=PROTOCOL,
        price_cache=dr.sha256(dr.PATH),
        sign_draws=COUNT,
        summary=summary,
        selected=keep,
        limits="All prices are model estimates from shared visible inputs. No transport outcomes. The order sign experiment is a screening diagnostic, not independent confirmation.",
    )
    (jf.REPORT / "price_marks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
