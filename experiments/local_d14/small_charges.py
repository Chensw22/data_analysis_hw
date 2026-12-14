"""Contrast small positive personal bills with all-retail spending at the same total."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.bills_d14.run import table, model, prediction
from experiments.local_d14.complete import CACHE, stats
from experiments.local_d14.evaluate import ART, REPORT, ROOT, SEEDS, compare, odds, sha256
from experiments.earth_d14.worker import load_manifest, split
from experiments.roster_cells_d14.worker import profiles
from experiments.zone_d14.assess import paired

SEED_BANK = (1401,) + SEEDS
PATH = CACHE / "small_charges.npz"


def transform(ids, cell, *, frame=None):
    x = table(ids, frame=frame)
    shop = x[:, 1] + x[:, 2]
    personal = x[:, 0] + x[:, 3] + x[:, 4]
    total = x[:, 5]
    mixed = (cell < 2) & (personal > 0) & (shop > 0)
    small = mixed & (20 * personal <= total)
    wide = mixed & (20 * personal <= 3 * total)
    r = np.flatnonzero(wide)
    changed = x.copy()
    changed[r, 1 + (x[r, 1] < x[r, 2]).astype(int)] += personal[r]
    changed[np.ix_(r, [0, 3, 4])] = 0
    np.testing.assert_array_equal(changed[r, :5].sum(1), total[r])
    np.testing.assert_array_equal(changed[:, 5:], x[:, 5:])
    return x, changed, small, wide


def generate(ids, y, g, cell):
    n = len(y)
    x, changed, small, wide = transform(ids, cell)
    result = {}
    for key, count in (("fresh", 4), ("alt", 5), ("fold", 5), ("test", 1)):
        size = len(ids) - n if key == "test" else n
        shifts = np.zeros((len(SEED_BANK), size))
        seen = np.zeros(size, bool)
        for j in range(count):
            t, q = split("full" if key == "test" else key + str(j))
            assert t.max() < n and not np.intersect1d(g[t], g[q]).size
            ix = q - n if key == "test" else q
            assert not seen[ix].any()
            seen[ix] = True
            use = q[wide[q]]
            for k, seed in enumerate(SEED_BANK):
                clf = model(x[t], y[t], seed)
                v = prediction(clf, changed[use]) - prediction(clf, x[use])
                shifts[k, ix[wide[q]]] = v
        if key == "fold":
            with np.load(ART / "local_d14/reference.npz") as z:
                np.testing.assert_array_equal(seen, z["known"])
        else:
            assert seen.all()
        result[key] = shifts
        print(key, "finished", flush=True)
    np.savez_compressed(
        PATH, ids=ids, group=g, y=y, cell=cell, seeds=SEED_BANK, small=small, wide=wide, **result
    )


def deltas(ids, y, g, cell):
    n = len(y)
    if not PATH.exists():
        generate(ids, y, g, cell)
    _, _, small, wide = transform(ids, cell)
    with np.load(PATH) as z:
        for key, v in dict(ids=ids, group=g, y=y, cell=cell, seeds=SEED_BANK, small=small, wide=wide).items():
            np.testing.assert_array_equal(z[key], v)
        raw = {k: np.concatenate((z[k], z["test"]), axis=1) for k in ("fresh", "alt", "fold")}
    raw["mean"] = (raw["fresh"] + raw["alt"]) / 2
    values = {}
    for key, effect in raw.items():
        assert np.isfinite(effect).all() and np.all(effect[:, ~wide] == 0)
        shift = effect.mean(0)
        values[key] = dict(
            wide=shift,
            small_half=small * shift / 2,
            small=small * shift,
            constant=small * 0.2,
            by_seed=small * effect,
        )
    for k in ("small", "small_half", "wide", "constant", "by_seed"):
        for val in values.values():
            np.testing.assert_allclose(val[k][..., n:], values["fresh"][k][..., n:], atol=1e-12, rtol=0)
    return values, small, wide


def export(name, ids, p, official):
    dest = CACHE / (name + ".csv")
    assert len(p) == len(ids) == 4277 and np.all((p > 0) & (p < 1))
    frame = pd.DataFrame({"PassengerId": ids, "Transported": p >= 0.5})
    frame.to_csv(dest, index=False)
    read = pd.read_csv(dest)
    np.testing.assert_array_equal(read.PassengerId, ids)
    np.testing.assert_array_equal(read.Transported, p >= 0.5)
    assert read.PassengerId.is_unique and read.Transported.dtype == bool
    return dict(
        file=str(dest.relative_to(ROOT)),
        sha256=sha256(dest),
        changes_from_official=int((read.Transported != official).sum()),
    )


def run():
    x, y, g, ids = load_manifest()
    cell, _ = profiles(x, g)
    n = len(y)
    values, small, wide = deltas(ids, y, g, cell)
    with np.load(CACHE / "predictions.npz") as z:
        for key, v in dict(ids=ids, y=y, group=g, cell=cell).items():
            np.testing.assert_array_equal(z[key], v)
        base = z["control_paid_pool"]
        anchors = {k: z[k] for k in ("fresh_paid", "alt_paid", "mean_paid", "fresh_base")}
    with np.load(ART / "local_d14/reference.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        old = z["primary"]
        known = z["known"]
    official = pd.read_csv(ART / "proposal_d13_neighborhood/submission.csv")
    np.testing.assert_array_equal(official.PassengerId, ids[n:])
    np.testing.assert_array_equal(old[n:] >= 0.5, official.Transported)
    assert np.sum((base[:n] >= 0.5) == y) == 7263
    report = dict(
        method="For complete mixed Earth bills, move RoomService, Spa and VRDeck to the larger of FoodCourt and ShoppingMall. Re-score with the same unmodified CatBoost model, and add the difference in logits. Small caps personal spending at 5% of total, wide at 15%. Constant adds 0.2 instead.",
        selection="Exploratory. After observing residuals and testing alternatives on seed 1401, compare the same two cuts and half and full strength. Include four extra seeds and a constant shift. Both full partitions reuse the same labels. The historical replay covers 8532 passengers and has a legacy calibration dependency.",
        train=n,
        small=int(small[:n].sum()),
        test_small=int(small[n:].sum()),
        wide=int(wide[:n].sum()),
        seeds=list(SEED_BANK),
        results={},
        legacy={},
        separate_seeds={},
    )
    for key, methods in values.items():
        if key == "fold":
            for k, d in methods.items():
                if k != "by_seed":
                    report["legacy"][k] = compare(y, old, d, np.flatnonzero(known))
                    report["legacy"][k]["test_delta"] = int(
                        ((odds(old[n:]) + d[n:] >= 0) != (old[n:] >= 0.5)).sum()
                    )
            continue
        rows = {}
        for k, d in methods.items():
            if k == "by_seed":
                report["separate_seeds"][key] = [compare(y, base, dd, np.arange(n)) for dd in d]
                continue
            p = expit(odds(base) + d)
            stat = stats(y, g, base, p)
            stat["orders"] = paired(g, y, base[:n], d[:n])
            stat["net_by_fresh_fold"] = [compare(y, base, d, split(f"fresh{j}")[1])["net"] for j in range(4)]
            stat["other_anchors_net"] = {a: compare(y, v, d, np.arange(n))["net"] for a, v in anchors.items()}
            rows[k] = stat
        report["results"][key] = rows
        print(key, {k: (s["net"], s["log_gain"]) for k, s in rows.items()})
    print("historical", report["legacy"])
    print("seeds", [s["net"] for s in report["separate_seeds"]["mean"]])
    for k, row in report["results"]["mean"].items():
        if row["net"] > 0:
            d = values["mean"][k]
            row["export"] = export(
                "charges_" + k, ids[n:], expit(odds(base[n:]) + d[n:]), official.Transported
            )
    (REPORT / "small_charges.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
