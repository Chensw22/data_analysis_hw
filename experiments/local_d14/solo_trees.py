"""Re-test the archived compact and budget trees on solo unbilled Earth travelers."""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from experiments.earth_d14.worker import load_manifest, split
from experiments.local_d14.complete import CACHE
from experiments.local_d14.evaluate import ART, REPORT, ROOT, compare, odds
from experiments.roster_cells_d14.worker import profiles
from experiments.zone_d14.assess import paired
from full_roster_booking_validation_n23 import predictor, data as old_data

PATH = CACHE / "solo_trees.npz"


def old_predictions(ids, y, g):
    raw, labels, groups, fold = old_data()
    n = len(y)
    np.testing.assert_array_equal(ids[:n], raw.PassengerId)
    np.testing.assert_array_equal(groups.astype(int), g[:n])
    np.testing.assert_array_equal(labels, y)
    for k in range(8):
        assert not np.intersect1d(g[:n][fold == k], g[:n][fold != k]).size
    pred = []
    for name in ("cat", "budget"):
        with np.load(ART / f"nov23_full_roster_booking_validation/{name}.npz") as z:
            for key, val in dict(passenger=ids[:n], fold=fold, y=y).items():
                np.testing.assert_array_equal(z[key], val)
            pred.append(z["p"])
    return np.stack(pred)


def generate(ids, y, g):
    n = len(y)
    table = pd.concat(
        [
            pd.read_csv(
                ROOT / f"data/official/{s}.csv", usecols=lambda field: field not in ("Transported", "Name")
            )
            for s in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(table.PassengerId, ids)
    trees = [predictor(name, table, y.astype(bool)) for name in ("cat", "budget")]
    fresh = [split("fresh" + str(k)) for k in range(4)]
    alt = [split("alt" + str(k)) for k in range(5)]
    other = GroupKFold(8, shuffle=True, random_state=20261216).split(y, groups=g[:n])
    fitted = {}
    for key, sets in dict(fresh=fresh, alt=alt, repeat=other, full=[split("full")]).items():
        p = np.full((2, len(g)), np.nan)
        for k, (t, q) in enumerate(sets):
            assert t.max() < n and not np.intersect1d(g[t], g[q]).size
            assert np.isnan(p[:, q]).all()
            for j, tree in enumerate(trees):
                p[j, q] = tree(t, q, k)
            print(key, k, len(t), len(q), flush=True)
        keep = p[:, n:] if key == "full" else p[:, :n]
        assert np.all((keep > 0) & (keep < 1))
        fitted[key] = keep
    np.savez_compressed(PATH, ids=ids, y=y, group=g, **fitted)


def run():
    x, y, g, ids = load_manifest()
    n = len(y)
    cell, _ = profiles(x, g)
    active = (cell == 4) & x.BookingSize.eq(1).to_numpy()
    if not PATH.exists():
        generate(ids, y, g)
    with np.load(PATH) as z:
        for k, v in dict(ids=ids, group=g, y=y).items():
            np.testing.assert_array_equal(z[k], v)
        panels = {k: z[k] for k in ("fresh", "alt", "repeat")}
        full = z["full"]
    panels["archive"] = old_predictions(ids, y, g)
    panels["pooled"] = (panels["fresh"] + panels["alt"]) / 2
    with np.load(CACHE / "itinerary.npz") as z:
        for k, v in dict(ids=ids, group=g, y=y).items():
            np.testing.assert_array_equal(z[k], v)
        p = z["chosen"]
        a = z["aligned"]
    with np.load(ART / "local_d14/reference.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        old = z["primary"]
    report = dict(
        method="Compact CatBoost and the same archived budget-state recipe, refitted on unmodified full training folds. Transfer on Earth solo passengers with no positive charges. Direct and half log-odds transfer. Archive = original split that motivated the test. Repeat = new eight-fold partition seed 20261216. Labels reused across all comparisons.",
        active=int(active[:n].sum()),
        test=int(active[n:].sum()),
        results={},
    )
    port = x.Side.eq("P").to_numpy(bool, na_value=False)
    for key, bank in panels.items():
        pair = np.c_[bank, full]
        out = {}
        for name, v in dict(compact=pair[0], budget=pair[1], average=pair.mean(0)).items():
            result = {}
            for label, b in (("mixed", p), ("aligned", a), ("legacy", old)):
                use = active[:n] & np.isfinite(b[:n])
                d = np.where(active, odds(v) - odds(b), 0)
                r = compare(y, b, d, np.flatnonzero(use))
                r["half"] = compare(y, b, 0.5 * d, np.flatnonzero(use))
                r["port"] = compare(y, b, d, np.flatnonzero(use & port[:n]))
                r["test_changes"] = int(np.sum(active[n:] & ((v[n:] >= 0.5) != (b[n:] >= 0.5))))
                if key == "fresh" and label == "aligned":
                    r["paired"] = paired(g, y, b[:n], d[:n])
                result[label] = r
            out[name] = result
        report["results"][key] = out
        print(
            key,
            {name: [(v["net"], v["log_gain"]) for v in row.values()] for name, row in out.items()},
            flush=True,
        )
    (REPORT / "solo_trees.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
