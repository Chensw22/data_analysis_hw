"""Check the saved development sequence on different complete training groups."""

import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.local_d14 import age_band, cryosleep, payer_age, peer_sleep, small_charges
from experiments.local_d14.booking3 import (
    output_dir,
    DIR,
    SEED,
    WEIGHT,
    SEEDS,
    partition,
    profiles,
    split,
    load_manifest,
)
from experiments.local_d14.complete import CACHE
from experiments.local_d14.evaluate import REPORT, compare, odds
from experiments.local_d14.itinerary import itinerary_features, inputs, inner_teacher
from experiments.zone_d14.assess import paired
from experiments.local_d14.selective import switches
from experiments.zone_d14.paid import masks
from experiments.causilo_cluster_context_d02.geometry import distances


def predictions(x, y, g, ids, cell, blocked=False, *, repeat=False, macro=False, seed=None):
    directory = output_dir(blocked, repeat, macro, seed)
    n = len(y)
    first, second, regional, ranked = np.full((4, n), np.nan)
    peaks = []
    for k in range(4 if blocked else 3):
        t, q = split(g, n, k, blocked, repeat=repeat, macro=macro, seed=seed)
        for model_seed, out in zip((*SEEDS, 0), (first, second, ranked), strict=True):
            ask = q if model_seed else q[cell[q] < 2]
            with np.load(directory / f"{k}_{model_seed}.npz") as z:
                for field, value in dict(
                    ids=ids[ask], q=ask, t=t, labels=y[t], seed=model_seed, weights=WEIGHT
                ).items():
                    np.testing.assert_array_equal(z[field], value)
                out[ask] = z["p"]
                peaks.append(int(z["peak"]))
        dist, route = distances(x, t, q)
        for j in range(6):
            selected = np.sort(t[np.argsort(dist[:, j], kind="stable")[:2048]])
            ask = q[route == j]
            with np.load(directory / f"regional_{k}_{j}.npz") as z:
                np.testing.assert_array_equal(z["train"], selected)
                np.testing.assert_array_equal(z["query"], ask)
                assert np.isnan(regional[ask]).all()
                regional[ask] = z["p"]
                peaks.append(round(float(z["max_rss_mib"])))
    assert np.all(np.isfinite([first, second, regional]))
    np.testing.assert_array_equal(np.isfinite(ranked), cell[:n] < 2)
    return (first + second) / 2, regional, ranked, max(peaks)


def stages(x, y, g, ids, fold, global_pair, regional, ranked, *, inner=None, split_rows=None):
    n = len(y)
    cell = profiles(x, g)[0]
    base = (global_pair + regional) / 2
    paid = np.where(cell[:n] < 2, (ranked + base) / 2, base)
    results = dict(global_pair=global_pair, blend=base, ranked=paid)
    teacher_x = np.c_[inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)]
    bills, changed, small, _ = small_charges.transform(ids, cell, frame=x)
    mars = cryosleep.groups(x, g)
    rows, _, _, fields = peer_sleep.design(x, g)
    sleep = np.zeros(len(ids), bool)
    sleep[rows] = np.isin(2 * (fields[rows, 0] - 2) + fields[rows, 3], peer_sleep.PAIR)
    itinerary = itinerary_features(x, g)[3]["route_count"]
    age = age_band.age_codes(x, g)
    targets = payer_age.populations(x, cell)[0]
    coefficients = []
    if split_rows is None:
        splits = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(fold.max() + 1)]
    else:
        splits = [split_rows]
    for t, q in splits:
        assert not np.intersect1d(g[t], g[q]).size

        def record(name, p):
            a = results.setdefault(name, np.full(n, np.nan))
            assert np.isfinite(p).all() and np.isnan(a[q]).all()
            a[q] = p

        use = q[small[q]]
        effect = np.zeros(n)
        for seed in small_charges.SEED_BANK:
            model = small_charges.model(bills[t], y[t], seed)
            effect[use] += small_charges.prediction(model, changed[use]) - small_charges.prediction(
                model, bills[use]
            )
        v = expit(odds(paid[q]) + 0.5 * effect[q] / len(small_charges.SEED_BANK))
        record("small_charges", v)
        v = np.where(mars[0][q], cryosleep.estimate(mars, t, q, y, g), v)
        record("mars", v)
        p = inner_teacher(teacher_x, g, y, t)[t]
        if inner is not None:
            inner.append((t, q, p))
        res = y[t] - p
        w = p * (1 - p)

        def step(z, penalty):
            return (z @ res) / (penalty + (z * z) @ w)

        peer = step(4 * w * sleep[t], 10)
        v = expit(odds(v) + peer * sleep[q] * (4 * v * (1 - v)))
        record("peer_sleep", v)
        path = step(itinerary[t].astype(float), 8)
        v = expit(odds(v) + path * itinerary[q])
        record("itinerary", v)
        grad = np.bincount(age[t], weights=res, minlength=14)[:13]
        weight = np.bincount(age[t], weights=w, minlength=14)[:13]
        d, window = age_band.score_shift([(q, grad, weight)], age, age_band.intervals(), 16)
        v = expit(odds(v) + d[q])
        record("age_band", v)
        teen, young = (targets[k] for k in ("teen_focus", "young_major"))
        a = step(teen[t].astype(float), 16)
        b = step(young[t].astype(float), 16)
        v = expit(odds(v) + a * teen[q] + b * young[q])
        record("payer_age", v)
        coefficients.append(
            dict(
                orders=len(np.unique(g[q])),
                rows=len(q),
                sleeper=peer,
                route=path,
                age=window[0],
                teen=a,
                young=b,
            )
        )
    use = slice(None) if split_rows is None else split_rows[1]
    assert all(np.all((v[use] > 0) & (v[use] < 1)) for v in results.values())
    return results, coefficients


def check(x, y, g, ids):
    n = len(y)
    with np.load(CACHE / "aligned.npz") as z:
        for k, v in dict(ids=ids, group=g, y=y).items():
            np.testing.assert_array_equal(z[k], v)
        fold = z["folds"]
        inputs = [z[k][:n] for k in ("global_pair", "regional", "ranked")]
        expected = dict(ranked=z["paid"][:n], small_charges=z["refined"][:n])
    for k in ["charges_sleep", "peer_sleep", "itinerary", "age_band", "payer_age"]:
        with np.load(CACHE / (k + ".npz")) as z:
            np.testing.assert_array_equal(z["ids"], ids)
            expected["mars" if k == "charges_sleep" else k] = z["aligned"][:n]
    results, _ = stages(x, y, g, ids, fold, *inputs)
    for k, b in expected.items():
        np.testing.assert_allclose(results[k], b, atol=1e-10, rtol=0, err_msg=k)
        np.testing.assert_array_equal(results[k] >= 0.5, b >= 0.5)
    return expected["payer_age"], max(float(np.max(abs(b - results[k]))) for k, b in expected.items())


def summary(y, g, fold, b, v):
    d = odds(v) - odds(b)
    row = compare(y, b, d, np.arange(len(y)))
    row["orders"] = paired(g, y, b, d)
    row["by_fold"] = [compare(y, b, d, np.flatnonzero(fold == k))["net"] for k in range(fold.max() + 1)]
    row["correct"] = int(np.sum((v >= 0.5) == y))
    row["accuracy"] = row["correct"] / len(y)
    assert sum(row["by_fold"]) == row["net"] == row["correct"] - np.sum((b >= 0.5) == y)
    return row


def run():
    x, y, g, ids = load_manifest()
    n = len(y)
    assert not np.intersect1d(g[:n], g[n:]).size
    reference, err = check(x, y, g, ids)
    print("four-fold replay", err, flush=True)
    fold = partition(g, n)
    cell = profiles(x, g)[0]
    first, region, ranked, peak = predictions(x, y, g, ids, cell)
    scores, coefs = stages(x, y, g, ids, fold, first, region, ranked)
    report = dict(
        protocol="Permute sorted unique booking IDs with NumPy seed 20261217, modulo three. Use the complementary orders for every fit, including the global pair, six regional and two Earth payer contexts per fold. Apply the stored payer_age sequence at penalty 16. No model or threshold selected on this split before scoring.",
        limits="Reuses labels previously seen during development. Training sizes and contexts differ. No scores are combined across fold schemes. The booking bootstrap is conditional on fitted predictions.",
        seed=SEED,
        rows=n,
        orders=len(np.unique(g[:n])),
        max_worker_mib=peak,
        max_four_fold_replay_error=err,
        coefficients=coefs,
        stages={},
    )
    before = first
    for name, v in scores.items():
        row = summary(y, g, fold, before, v)
        print(name, row["correct"], row["net"], row["log_gain"], row["by_fold"])
        report["stages"][name] = row
        before = v
    v = scores["payer_age"]
    for label, base in dict(
        over_base=scores["blend"], over_itinerary=scores["itinerary"], against_fourfold=reference
    ).items():
        report[label] = summary(y, g, fold, base, v)
    # Transfer the three frozen rules to two complete within-fold references.
    # The historical incumbent cannot be refitted on these training groups.
    pay = masks(ids)[0][:n]
    party = (cell[:n] == 4) & (x.BookingSize.to_numpy()[:n] > 1)
    shift = odds(scores["age_band"]) - odds(scores["itinerary"])
    report["substitute_references"] = {}
    for name in ("global_pair", "blend"):
        b = scores[name]
        d = switches(b, scores["itinerary"], pay, party)
        rules = dict(itinerary_paid_up=d["paid_up"], itinerary_joint=d["joint"], age_band=shift)
        controls = {label: summary(y, g, fold, b, expit(odds(b) + change)) for label, change in rules.items()}
        report["substitute_references"][name] = controls
        print(name, {k: (v["net"], v["log_gain"]) for k, v in controls.items()})
    with np.load(CACHE / "predictions.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        original = z["common_wrong"]
    wrong4 = (reference >= 0.5) != y
    wrong3 = (v >= 0.5) != y
    report["error_overlap"] = dict(
        original_45=int(original.sum()),
        four_and_three=int((wrong3 & wrong4).sum()),
        original_and_both=int((original & wrong3 & wrong4).sum()),
        common_by_cell=np.bincount(cell[:n][original & wrong3 & wrong4], minlength=6).tolist(),
    )
    report["shortfall"] = (98 * n + 99) // 100 - report["stages"]["payer_age"]["correct"]
    np.savez_compressed(DIR / "comparison.npz", ids=ids[:n], y=y, group=g[:n], fold=fold, **scores)
    (REPORT / "booking3.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
