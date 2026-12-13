"""Compare conditional completions for a single missing passenger attribute.

For a query lacking one registration field, average the predictions from donor
values of that field. The donor search excludes its value and all outcomes.
Use another tree with an alternate seed to check direction before transferring.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from catboost import CatBoostClassifier
from experiments.challenge_d13.readout import setup, stats
from experiments.receipt_index_directions_d05.run import get_rows, FEES
from experiments.lightpfn_d02.run import load_manifest
from scored_neighborhood_incumbent import odds
from experiments.catboost_single_missing_d03.run import CATEGORIES

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/local_d14"
ATTR = {
    "cabin": ["Deck", "CabinNumber", "Side"],
    "planet": ["HomePlanet"],
    "sleep": ["CryoSleep"],
    "age": ["Age"],
    "route": ["Destination"],
    "vip": ["VIP"],
}


def data(ids):
    frame, y, g, order = load_manifest()
    np.testing.assert_array_equal(ids, order)
    cats = {c: pd.get_dummies(frame[c].fillna("?")).to_numpy(float) for c in CATEGORIES}
    fields = dict(
        cats,
        Age=frame.Age.fillna(28).to_numpy()[:, None] / 21,
        CabinNumber=frame.CabinNumber.fillna(650).to_numpy()[:, None] / 450,
    )
    block = {name: np.column_stack([fields[k] for k in cols]) for name, cols in ATTR.items()}
    missing = np.column_stack([frame[c[0]].isna().to_numpy() for c in ATTR.values()])
    # No changes to the five expenses, including unobserved expenses.
    amounts = frame[FEES].fillna(0).to_numpy()
    common = np.c_[
        g / 1950,
        np.log1p(frame.BookingSize.to_numpy()) * 0.65,
        np.log1p(amounts) * 0.25,
        (amounts > 0) * 0.4,
        np.log1p(amounts.sum(1)) * 0.6,
    ]
    distances = {
        name: np.column_stack([common] + [v for k, v in block.items() if k != name]) for name in ATTR
    }
    for c in CATEGORIES:
        frame[c] = frame[c].fillna("?").astype(str)
    return frame, y, g, missing, distances


def estimate(t, q, source):
    x, y, g, miss, distances = source
    assert not np.intersect1d(g[t], g[q]).size
    params = dict(
        iterations=280,
        learning_rate=0.055,
        l2_leaf_reg=5,
        depth=6,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    models = [
        CatBoostClassifier(**params, random_seed=seed).fit(x.iloc[t], y[t], cat_features=sorted(CATEGORIES))
        for seed in (441, 1414)
    ]
    query = np.zeros((len(q), 2))
    shuffled = np.zeros_like(query)
    for j, (name, cols) in enumerate(ATTR.items()):
        loc = np.flatnonzero(miss[q, j] & (miss[q].sum(1) == 1))
        if not len(loc):
            continue
        use = t[~miss[t, j]]
        rows = q[loc]
        d = cdist(distances[name][rows], distances[name][use], "sqeuclidean")
        # A party contributes at most one equivalent observation across duplicate donors.
        idx = np.argpartition(d, 31, axis=1)[:, :32]
        distance = np.take_along_axis(d, idx, axis=1)
        donor = use[idx]
        w = np.exp(-distance / np.maximum(distance.mean(1, keepdims=True), 1e-6))
        w = w / np.bincount(g)[g[donor]]
        w /= w.sum(1, keepdims=True)
        matched = x.iloc[np.repeat(rows, 32)].copy()
        null = matched.copy()
        for col in cols:
            values = x[col].to_numpy()[donor]
            matched[col] = values.ravel()
            null[col] = np.roll(values, len(rows) // 2, axis=0).ravel()
        for i, m in enumerate(models):

            def prob(frame):
                return m.predict_proba(frame, thread_count=1)[:, 1]

            before = odds(prob(x.iloc[rows]))
            for sample, out in [(matched, query), (null, shuffled)]:
                forecast = (prob(sample).reshape(len(rows), 32) * w).sum(1)
                out[loc, i] = odds(forecast) - before

    def shared(a):
        return np.where(a[:, 0] * a[:, 1] > 0, np.sign(a[:, 0]) * np.min(abs(a), axis=1), 0.0)

    return np.column_stack([shared(query), shared(shuffled), query.mean(1)]) * 0.5


def hide_fields(s):
    """As an alternative to imputation, learn from fully observed registrations with one field hidden."""
    from experiments.bills_d14.run import model, prediction

    ids, g, y, current, held, views, anchors, gates = s
    frame, _, _, order = load_manifest()
    np.testing.assert_array_equal(ids, order)
    n = len(y)
    valid = np.column_stack([frame[c[0]].isna().to_numpy() for c in ATTR.values()]).sum(1)
    hidden = []
    # Keep feature order fixed. Assign an observed missing pattern to all rows.
    matrix = pd.get_dummies(frame, dummy_na=True, dtype=float)
    x = matrix.to_numpy(float)
    for fields in ATTR.values():
        mask = np.array([any(k == c or k.startswith(c + "_") for c in fields) for k in matrix.columns])
        donor = np.flatnonzero(frame[fields[0]].isna())[0]
        z = x.copy()
        z[:, mask] = x[donor, mask]
        hidden.append(z)
    changes = {p: np.full(len(ids), np.nan) for p in anchors}
    for tag in views:
        t, q = get_rows(tag)
        assert not np.intersect1d(g[t], g[q]).size
        fit = t[valid[t] == 0]
        ask = q[valid[q] == 1]
        design = np.concatenate([z[fit] for z in hidden])
        d = []
        for seed in (441, 1414):
            raw = model(x[t], y[t], seed)
            masked = model(design, np.tile(y[fit], len(hidden)), seed)
            d.append(prediction(masked, x[ask]) - prediction(raw, x[ask]))
        result = changes["alt" if tag.startswith("alt") else "fold"]
        result[q] = 0.0
        result[ask] = 0.5 * np.where(d[0] * d[1] > 0, np.sign(d[0]) * np.minimum(abs(d[0]), abs(d[1])), 0.0)
        print(tag, flush=True)
    print("mask", stats(s, changes))
    np.savez_compressed(
        OUT / "hidden.npz",
        ids=ids[n:],
        delta=changes["fold"][n:],
        fold=changes["fold"][:n],
        alt=changes["alt"][:n],
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        s = setup()
        ids, g, y, prod, matched, views, anchors, gates = s
        n = len(y)
        source = data(ids)
        bank = {k: np.full((len(ids), 3), np.nan) for k in ("fold", "alt")}
        for tag in ["full"] + [pref + str(k) for pref in bank for k in range(5)]:
            t, q = get_rows(tag)
            bank["alt" if tag.startswith("alt") else "fold"][q] = estimate(t, q, source)
            print(tag, "complete", flush=True)
        for i, name in enumerate(("matched", "shuffled", "average")):
            d = {key: v[:, i] for key, v in bank.items()}
            print(name, stats(s, d), flush=True)
            if i == 0:
                np.savez_compressed(
                    OUT / "registration.npz",
                    ids=ids[n:],
                    delta=d["fold"][n:],
                    fold=d["fold"][:n],
                    alt=d["alt"][:n],
                    control=bank["fold"][:n, 1],
                )
        hide_fields(s)
