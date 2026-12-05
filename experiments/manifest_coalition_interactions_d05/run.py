"""Recalibrate cross-block contributions measured by all sixteen real-manifest substitutions."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.booking_conformity_ranks_d04.run import readout
from experiments.catboost_single_missing_d03.run import CATEGORIES, fit
from experiments.receipt_index_directions_d05.run import get_rows, FEES
from experiments.receipt_heterogeneity_d05.evaluate import odds
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "manifest_coalition_interactions_d05"
REPORT = ROOT / "reports" / OUT.name
BLOCKS = (
    ("HomePlanet", "CryoSleep", "Destination", "Age", "VIP"),
    ("Deck", "Side", "CabinNumber", "BookingSize"),
    ("RoomService", "FoodCourt", "ShoppingMall"),
    ("Spa", "VRDeck"),
)
ORDER = np.array([i.bit_count() for i in range(16)])
METHODS = ("all_interactions", "pairs", "higher_orders")


def table(ids):
    frame = pd.concat(
        [pd.read_csv(ROOT / f"data/official/{part}.csv") for part in ("train", "test")], ignore_index=True
    )
    np.testing.assert_array_equal(frame.PassengerId, ids)
    frame[["Deck", "CabinNumber", "Side"]] = frame.Cabin.str.split("/", expand=True)
    frame["CabinNumber"] = pd.to_numeric(frame.CabinNumber)
    frame["BookingSize"] = frame.groupby(frame.PassengerId.str[:4]).PassengerId.transform("size")
    for c in CATEGORIES:
        frame[c] = frame[c].fillna("__MISSING__").astype(str)
    columns = [c for block in BLOCKS for c in block]
    assert len(set(columns)) == len(columns)
    frame = frame[columns].copy()
    frame["TotalPaid"] = frame[FEES].sum(axis=1, min_count=5)
    return frame


def interactions(values):
    coefficients = values.copy()
    for bit in (1, 2, 4, 8):
        active = np.flatnonzero(np.arange(16) & bit)
        coefficients[:, active] -= coefficients[:, active ^ bit]
    for subset in range(16):
        inside = (np.arange(16) & subset) == np.arange(16)
        np.testing.assert_allclose(coefficients[:, inside].sum(axis=1), values[:, subset], atol=2e-10)
    return coefficients


def decompose(model, x, bg, ask):
    # Map local pair slots to each feature just once. Query and background use identical preprocessing.
    columns = x.columns
    qa = x.iloc[np.repeat(ask, len(bg))].reset_index(drop=True)
    ref = x.iloc[np.tile(bg, len(ask))].reset_index(drop=True)
    values = np.empty((len(ask), 16))
    for code in range(16):
        hybrid = pd.DataFrame(
            {c: (qa if code & (1 << j) else ref)[c] for j, block in enumerate(BLOCKS) for c in block}
        )
        hybrid["TotalPaid"] = hybrid[FEES].sum(axis=1, min_count=5)
        pred = model.predict(hybrid[columns], prediction_type="RawFormulaVal", thread_count=2)
        values[:, code] = pred.reshape(len(ask), len(bg)).mean(1)
    np.testing.assert_allclose(
        values[:, 15], model.predict(x.iloc[ask], prediction_type="RawFormulaVal", thread_count=2), atol=1e-10
    )
    np.testing.assert_allclose(values[:, 0], values[0, 0], atol=1e-10)
    return values[:, 15], interactions(values)


def shuffle(raw, home, nfit, seed):
    edges = np.quantile(raw[:nfit], np.arange(1, 10) / 10)
    cells = pd.DataFrame(dict(bin=np.digitize(raw, edges), home=home, query=np.arange(len(raw)) >= nfit))
    rng = np.random.default_rng(seed)
    perm = np.arange(len(raw))
    for ix in cells.groupby(list(cells), sort=True).indices.values():
        perm[ix] = rng.permutation(ix)
    return perm


def bank(x, y, train, cal, q, seed):
    rng = np.random.default_rng(seed)
    model = fit(x, y, train)
    pred = model.predict(x.iloc[train], prediction_type="RawFormulaVal", thread_count=2)
    bg = train[[rng.choice(bin_) for bin_ in np.array_split(np.argsort(pred, kind="stable"), 8)]]
    margin, parts = decompose(model, x, bg, np.r_[cal, q])
    perm = shuffle(margin, x.HomePlanet.to_numpy()[np.r_[cal, q]], len(cal), seed)

    def normalized(values):
        center = values[: len(cal)].mean(0)
        scale = values[: len(cal)].std(0).clip(0.12)
        return (values - center) / scale

    basic = np.column_stack(
        [np.ones(len(parts)), normalized(np.column_stack([margin, parts[:, ORDER == 1]]))]
    )

    def probability(features):
        return readout(features, margin, y[cal], len(cal))

    base = probability(basic)
    preds = []
    for mask in (ORDER >= 2, ORDER == 2, ORDER >= 3):
        v = normalized(parts[:, mask])
        preds.append([probability(np.column_stack([basic, a])) for a in (v, v[perm])])
    return base, np.array(preds), bg, parts[len(cal) :], margin[len(cal) :]


def run(tag, x, ids, y):
    t, q = get_rows(tag)
    g = ids.astype("U4")
    unique = np.unique(g[t])
    left = np.random.default_rng(6114).permutation(unique)[: len(unique) // 2]
    a = t[np.isin(g[t], left)]
    b = t[~np.isin(g[t], left)]
    assert not np.isin(g[t], g[q]).any()
    banks = [bank(x, y, fitrows, cal, q, seed) for fitrows, cal, seed in ((a, b, 1842), (b, a, 1719))]
    path = OUT / f"{tag}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        ids=ids[q],
        q=q,
        t=t,
        a=a,
        b=b,
        labels=y[t],
        base=[r[0] for r in banks],
        p=[r[1] for r in banks],
        bg=[r[2] for r in banks],
        parts=[r[3] for r in banks],
        margin=[r[4] for r in banks],
        protocol=sha256(REPORT / "protocol.json"),
    )
    tmp.replace(path)
    print(tag, len(q), flush=True)


def read(tag, ids, y, t, q):
    g = ids.astype("U4")
    check_t, check_q = get_rows(tag)
    np.testing.assert_array_equal(t, check_t)
    np.testing.assert_array_equal(q, check_q)
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (("ids", ids[q]), ("q", q), ("t", t), ("labels", y[t])):
            np.testing.assert_array_equal(z[k], v)
        a, b = z["a"], z["b"]
        np.testing.assert_array_equal(np.sort(np.r_[a, b]), t)
        assert not np.isin(g[a], g[b]).any() and not np.isin(g[t], g[q]).any()
        for ix, train in zip(z["bg"], (a, b), strict=True):
            assert len(np.unique(ix)) == 8 and np.isin(ix, train).all()
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        np.testing.assert_allclose(z["parts"].sum(axis=2), z["margin"], atol=2e-10)
        base = expit(odds(z["base"]).mean(0))
        p = expit(odds(z["p"]).mean(0))
        assert p.shape == (3, 2, len(q))
    return np.broadcast_to(base, (3, len(q))), p


if __name__ == "__main__":
    from experiments.independent_booking_partition_d05.assess import assess

    OUT.mkdir(exist_ok=True)
    ids, y, *_ = load_booking_conformity()
    x = table(ids)
    with threadpool_limits(2):
        for tag in sys.argv[1:]:
            if tag == "report":
                assess(OUT, REPORT, read, METHODS, "rank_first_manifest_coalition_interactions")
            else:
                run(tag, x, ids, y)
