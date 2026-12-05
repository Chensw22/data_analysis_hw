"""Grow honest trees for changes in the service-use/outcome association across registrations."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "receipt_heterogeneity_d05"
FEES = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
STATES = (np.arange(32)[:, None] >> np.arange(5)) & 1
PARTIAL = np.arange(243)[:, None] // (3 ** np.arange(5)) % 3
MATCH = np.all((PARTIAL[:, None, :] == 2) | (PARTIAL[:, None, :] == STATES[None, :, :]), axis=2).astype(float)


def prepare(ids):
    df = pd.concat(
        [pd.read_csv(ROOT / f"data/official/{part}.csv") for part in ("train", "test")], ignore_index=True
    )
    np.testing.assert_array_equal(ids, df.PassengerId)
    groups = df.PassengerId.str[:4].to_numpy()
    df["Deck"], df["Side"] = df.Cabin.str.split("/").str[0], df.Cabin.str.split("/").str[-1]
    df["CabinNumber"] = pd.to_numeric(df.Cabin.str.split("/").str[1])
    df["BookingSize"] = df.groupby(groups).PassengerId.transform("size")
    amounts = df[FEES].to_numpy()
    observed = np.isfinite(amounts)
    paid = amounts > 0
    code = np.where(observed, paid.astype(int), 2) @ (3 ** np.arange(5))
    flags = np.where(observed, paid.astype(float), np.nan)
    any_paid = np.where(paid.any(1), 1.0, np.where(observed.all(1), 0.0, np.nan))
    return (
        df,
        groups,
        df.CryoSleep.fillna("missing").astype(str).to_numpy(),
        code,
        np.column_stack([flags, any_paid]),
    )


def candidates(df, train):
    splits = []
    for col in ("HomePlanet", "Destination", "VIP", "Deck", "Side"):
        cat = df[col].astype("string").fillna("missing").to_numpy(str)
        for value in np.unique(cat[train]):
            splits.append((f"{col}={value}", cat == value))
    for col in ("Age", "CabinNumber", "BookingSize"):
        v = df[col].to_numpy(float)
        splits.append((f"{col} missing", ~np.isfinite(v)))
        for cut in np.unique(np.nanquantile(v[train], np.arange(1, 8) / 8)):
            splits.append((f"{col}≤{cut:g}", v <= cut))
    return [n for n, _ in splits], np.column_stack([m for _, m in splits])


def heterogeneity(masks, train, cells):
    left = masks[train].T.astype(float) @ cells[train]
    right = cells[train].sum(0) - left
    tables = np.stack([left, right]).reshape(2, len(left), -1, 4) + 0.5
    odds = np.log(tables) @ np.array([1.0, -1.0, -1.0, 1.0])
    variance = (1 / tables).sum(axis=(0, 3))
    return ((odds[0] - odds[1]) ** 2 / variance).sum(1)


def leaves(t, e, q, masks, cells, names, trace, path=()):
    if len(path) < 3 and len(t) >= 192:
        weights = masks[t].sum(0)
        ok = (weights >= 96) & (len(t) - weights >= 96)
        if ok.any():
            col = int(np.argmax(np.where(ok, heterogeneity(masks, t, cells), -np.inf)))
            trace.append(dict(path=list(path), split=names[col], growth=len(t), estimation=len(e)))
            for side in (False, True):
                yield from leaves(
                    t[masks[t, col] == side],
                    e[masks[e, col] == side],
                    q[masks[q, col] == side],
                    masks,
                    cells,
                    names,
                    trace,
                    (*path, int(side)),
                )
            return
    yield e, q


def distribution(code, prior, strength):
    counts = np.bincount(code, minlength=len(MATCH))
    mask = counts > 0
    counts, compatible = counts[mask], MATCH[mask]
    p = prior.copy()
    for _ in range(10):
        z = compatible @ p
        mass = (counts / z) @ compatible * p + strength * prior
        nxt = mass / mass.sum()
        if np.max(abs(p - nxt)) < 1e-9:
            return nxt
        p = nxt
    return p


def likelihood(train, asked, y, code, baseline, strength):
    prob = np.stack([distribution(code[train[y[train] == c]], baseline[c], strength) for c in (0, 1)])
    ll = np.log(MATCH[code[asked]] @ prob.T)
    return prob, ll[:, 1] - ll[:, 0]


def fit_fold(tag, ids, y, t, q, data):
    df, groups, sleep, code, flags = data
    cross = GroupKFold(n_splits=2, shuffle=True, random_state=307)
    assert not np.intersect1d(groups[t], groups[q]).size
    labels = np.zeros(len(ids), int)
    labels[: len(y)] = y
    cells = np.stack(
        [((flags == bit) & (labels == c)[:, None]) for c in (0, 1) for bit in (0, 1)], axis=2
    ).reshape(len(ids), -1)
    out = np.full((2, 3, len(q)), np.nan)
    trace = []
    for h, (grow, estimation) in enumerate(cross.split(t, groups=groups[t])):
        growth, est = t[grow], t[estimation]
        assert not np.intersect1d(groups[growth], groups[est]).size
        names, masks = candidates(df, growth)
        rng = np.random.default_rng(228 + h)
        shuffled = code.copy()
        for sl in np.unique(sleep[q]):
            g, e, local = (arr[sleep[arr] == sl] for arr in (growth, est, q))
            for c in (0, 1):
                rows = e[y[e] == c]
                shuffled[rows] = code[rng.permutation(rows)]
            prior, root_ll = likelihood(e, local, labels, code, np.full((2, 32), 1 / 32), 16.0)
            pos = np.searchsorted(q, local)
            out[h, 0, pos] = root_ll
            branches = []
            for leaf, query in leaves(g, e, local, masks, cells, names, branches):
                if len(query) == 0:
                    continue
                place = np.searchsorted(q, query)
                for i, source in enumerate((code, shuffled)):
                    # The true pattern of each query is unchanged in the placebo.
                    assert np.array_equal(source[query], code[query])
                    _, out[h, 1 + i, place] = likelihood(leaf, query, labels, source, prior, 64.0)
            trace.append(dict(half=h, sleep=sl, splits=branches))
    assert np.isfinite(out).all()
    return out.mean(0), trace


def run(tags):
    import json

    ids, y, _, known, _ = load_booking_conformity()
    data = prepare(ids)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    OUT.mkdir(exist_ok=True)
    for tag in tags:
        if tag == "full":
            t, q = np.arange(len(y)), np.arange(len(y), len(ids))
        else:
            k = int(tag[4:])
            t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        ll, trace = fit_fold(tag, ids, y, t, q, data)
        file = OUT / f"{tag}.npz"
        temp = file.with_suffix(".tmp.npz")
        np.savez_compressed(temp, t=t, labels=y[t], q=q, ids=ids[q], ll=ll, trace=json.dumps(trace))
        temp.replace(file)
        print(tag, len(q), flush=True)


if __name__ == "__main__":
    run(sys.argv[1:])
