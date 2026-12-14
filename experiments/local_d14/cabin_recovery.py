"""Evaluate exact cabin reconstruction with fresh masked controls on held bookings."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.cabin_slot_matching_d04.joint import complete, check_recovery
from experiments.local_d14.booking3 import split as three
from experiments.earth_d14.worker import split, load_manifest
from experiments.local_d14.evaluate import odds, compare, ART, REPORT, ROOT, sha256
from experiments.local_d14.complete import CACHE
from experiments.solo_zones_d14.affinity import inputs
from experiments.bills_d14.run import model, prediction
from experiments.zone_d14.assess import paired
from scored_neighborhood_incumbent import proxy, adjustments


def references(y, g, ids):
    n = len(y)
    with (
        np.load(CACHE / "payer_age.npz") as z,
        np.load(ART / "local_d14/reference.npz") as h,
        np.load(CACHE / "booking3/comparison.npz") as u,
        np.load(CACHE / "predictions.npz") as v,
    ):
        for k, b in dict(ids=ids, group=g, y=y).items():
            for source in (z, h, v):
                np.testing.assert_array_equal(source[k], b)
            np.testing.assert_array_equal(u[k], b[:n])
        p, a, hist = z["chosen"], z["aligned"], h["primary"]
        third = np.r_[u["payer_age"], a[n:]]
        common = v["common_wrong"] & ((third[:n] >= 0.5) != y) & ((a[:n] >= 0.5) != y)
    i, labels, prior, known, _ = proxy(True)
    np.testing.assert_array_equal(i, ids)
    np.testing.assert_array_equal(labels, y)
    other = expit(odds(prior) + adjustments(ids, prior, True))
    np.testing.assert_array_equal(np.isfinite(other[:n]), known)
    assert common.sum() == 881
    return dict(mixed=p, aligned=a, third=third, legacy=hist, alternate=other), common


def partitions(y, g):
    for name, count in [("fresh", 4), ("alt", 5), ("third", 3), ("fold", 5), ("full", 1)]:
        for k in range(count):
            t, q = (
                three(g, len(y), k) if name == "third" else split(name + str(k) if name != "full" else name)
            )
            assert not np.intersect1d(g[t], g[q]).size and t.max() < len(y)
            yield name, t, q


def align(deltas, n):
    def get(key):
        return deltas[key][..., :n]

    if deltas.keys() == {"full"}:
        # A single fit, with query rows at their original roster positions.
        return {"full": get("full")}
    aligned = dict(
        mixed=(get("fresh") + get("alt")) / 2,
        aligned=get("fresh"),
        third=get("third"),
        legacy=get("fold"),
        alternate=get("alt"),
    )
    for key in ("block", "repeat", "macro"):
        if key in deltas:
            aligned[key] = get(key)
    return aligned


def reconstruct(x, y, g, ids):
    frame = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{s}.csv", usecols=["PassengerId", "Cabin", "HomePlanet"])
            for s in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(frame.PassengerId, ids)
    order = frame.sort_values("PassengerId").reset_index(drop=True)
    # New masks, disjoint from the original 1,250 validation rows.
    known = np.flatnonzero(order.Cabin.notna())
    previous = np.random.default_rng(441).permutation(known)[:1250]
    pool = np.setdiff1d(known, previous)
    pool = pool[np.isin(order.PassengerId.to_numpy()[pool], ids[: len(y)])]
    simulated = np.zeros(len(ids), bool)
    checks = []
    for batch in np.array_split(np.random.default_rng(20261218).permutation(pool)[:1000], 4):
        blank = order.copy()
        blank.loc[batch, "Cabin"] = np.nan
        test = complete(blank, True)[0]
        check = check_recovery(test, order.iloc[batch])["exact"]
        assert check["emitted"] == check["correct"]
        checks.append(check)
        simulated |= np.isin(ids, test.loc[test.exact, "PassengerId"]) & np.isin(
            ids, order.iloc[batch].PassengerId
        )
    assert simulated.sum() == sum(v["correct"] for v in checks)
    path = ART / "cabin_slot_matching_d04/joint_planet.csv"
    recorded = pd.read_csv(path, keep_default_na=False)
    pd.testing.assert_frame_equal(complete(order, True)[0], recorded)
    recovered = recorded.set_index("PassengerId").reindex(ids)
    exact = recovered.exact.eq(True).to_numpy()
    assert not np.any(exact & simulated)
    np.testing.assert_array_equal(recovered.exact.notna(), x.Deck.isna())
    fixed = x.copy()
    for f in ("Deck", "Side", "CabinNumber"):
        fixed.loc[exact, f] = recovered[f].to_numpy()[exact]
    return (
        fixed,
        exact,
        simulated,
        dict(source=sha256(path), emitted_masks=checks, masked_rows=1000, seed=20261218),
    )


def design(x, g):
    fields = inputs(x, g)[0]
    pos = x.CabinNumber.to_numpy()
    star = x.Side.eq("S").to_numpy(float, na_value=np.nan)
    return np.c_[
        fields,
        pos,
        star,
        (2 * star - 1) * (pos + 1),
        pos / x.CabinNumber.groupby(x.Deck + x.Side).transform("max"),
    ]


def forecasts(x, fixed, y, g, exact, simulated):
    src = design(x, g)
    blank = x.copy()
    blank.loc[simulated, ["Deck", "Side", "CabinNumber"]] = pd.NA
    absent = design(blank, g)
    restored = design(fixed, g)
    # Reference and restored use the same numeric coordinates for the original complete passengers.
    np.testing.assert_allclose(restored[simulated], src[simulated])
    assert src.shape == restored.shape == absent.shape
    out = {}
    for key, t, q in partitions(y, g):
        ix = q[(exact | simulated)[q]]
        dest = out.setdefault(key, np.full((2, len(g)), np.nan))
        assert np.isnan(dest[:, ix]).all()
        pair = np.zeros((2, len(ix)))
        for seed in (441, 17771, 20261214):
            tree = model(src[t], y[t], seed)
            pair += prediction(tree, np.vstack([absent[ix], restored[ix]])).reshape(2, len(ix)) / 3
        dest[:, ix] = pair
    return out


def run():
    x, y, g, ids = load_manifest()
    n = len(y)
    refs, common = references(y, g, ids)
    file = CACHE / "cabin_recovery.npz"
    if not file.exists():
        f, e, s, m = reconstruct(x, y, g, ids)
        out = forecasts(x, f, y, g, e, s)
        np.savez_compressed(file, ids=ids, y=y, group=g, exact=e, sim=s, metadata=json.dumps(m), **out)
    with np.load(file) as z:
        for k, b in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[k], b)
        e, s, m = z["exact"], z["sim"], json.loads(str(z["metadata"]))
        raw = {k: z[k] for k in ("fresh", "alt", "third", "fold", "full")}
    assert m["source"] == sha256(ART / "cabin_slot_matching_d04/joint_planet.csv")
    report = dict(
        protocol="Use an unchanged three-seed CatBoost teacher and vary the cabin, signed number and relative position for each held query. Only impute when all feasible home-compatible roster assignments agree. Mask four additional sets of 250 registered training rows, disjoint from the earlier 1250, to measure both reconstruction and the predictive value of seeing the true cabin. Only the actual gaps are eligible for export.",
        limitations="All panels reuse labels. Historical anchor excludes 161 rows. Masked tests keep the measured cabin in the teacher training set for other folds. Tests on simulated gaps use only the teacher, with no prior passenger forecast.",
        reconstruction=m,
        train=int(e[:n].sum()),
        test=int(e[n:].sum()),
        common=int(np.sum(common & e[:n])),
        validation={},
    )
    panels = align(raw, n)
    for name, (absent, restored) in panels.items():
        b = refs[name][:n]
        valid = np.isfinite(b)
        np.testing.assert_array_equal(np.isfinite(absent), valid & (s | e)[:n])
        delta = restored - absent
        indices = np.flatnonzero(valid & e[:n])
        subset = dict(
            masked=compare(y, expit(absent), delta, np.flatnonzero(valid & s[:n])),
            actual=compare(y, expit(absent), delta, indices),
        )
        for kind, change in dict(full=delta, half=delta / 2, teacher=restored - odds(b)).items():
            row = compare(y, b, change, indices)
            row["common_recovered"] = int(
                np.sum(common[indices] & (((odds(b[indices]) + change[indices]) >= 0) == y[indices]))
            )
            row["paired"] = paired(g, y, b, np.where(valid, np.where(e[:n], change, 0), np.nan))
            subset[kind] = row
        report["validation"][name] = subset
        print(name, [(k, v["net"], v["log_gain"]) for k, v in subset.items()])
    blank, rest = raw["full"][:, n:]
    report["test_edits"] = {}
    for name, b in (("local", refs["mixed"][n:]), ("incumbent", refs["legacy"][n:])):
        report["test_edits"][name] = [
            int(np.sum(e[n:] & ((odds(b) + change >= 0) != (b >= 0.5))))
            for change in (rest - blank, (rest - blank) / 2, rest - odds(b))
        ]
    print(report["test_edits"])
    (REPORT / "cabin_recovery.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
