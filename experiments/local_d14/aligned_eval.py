"""Score the original billing candidate with every component on the same four folds."""

import json

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.causilo_cluster_context_d02.geometry import distances
from experiments.local_d14.aligned_global import SEEDS, ROOT, OUT, WEIGHT, path, rows, load_manifest
from experiments.local_d14.complete import stats, DESIGN
from experiments.local_d14.evaluate import ART, REPORT, odds, compare, sha256
from experiments.local_d14.small_charges import deltas
from experiments.roster_cells_d14.worker import profiles
from experiments.zone_d14.assess import paired

REGION = ART / "causilo_four_member_context_d02"


def history(ids, y, g):
    """Count changes in the old reserve list. No assignment here enters the new fits."""
    n = len(y)
    loc = ART / "nov26_patched_cabins/known_0_1_2_3_4_5_6_7.npz"
    with (
        np.load(ART / "nov26_retained_order_mechanisms/aligned.npz") as a,
        np.load(DESIGN / "design.npz") as b,
        np.load(loc) as c,
    ):
        np.testing.assert_array_equal(a["passenger"], ids[:n])
        np.testing.assert_array_equal(b["group"], g)
        np.testing.assert_array_equal(c["row"], np.arange(n))
        known = a["known"]
        np.testing.assert_array_equal(known, c["prior"] >= 0)
        original = a["fresh"]
        held = np.isin(g[:n], g[:n][original & known])
        np.testing.assert_array_equal(held, b["reserved"][:n])
        lost = original & ~held
        assert np.all(np.bincount(g)[g[:n][lost]] == 1)
        return dict(
            initial=int(original.sum()),
            recoverable=int((original & known).sum()),
            held_with_companions=int(held.sum()),
            reassigned=int(lost.sum()),
            old_folds=np.bincount(b["folds"][0, :n][lost], minlength=5).tolist(),
        )


def predictions(x, ids, y, g, cell):
    n = len(y)
    short, first, second, regional, ranked = np.full((5, len(ids)), np.nan)
    folds = np.full(n, -1, int)
    peaks = []
    for j in (0, 1, 2, 3, "full"):
        if j == "full":
            t, q = np.arange(n), np.arange(n, len(ids))
            with np.load(REGION / "full_ordinary.npz") as z:
                np.testing.assert_array_equal(z["train"], t)
                np.testing.assert_array_equal(z["query"], q)
                short[q] = z["p"]
            file = ART / "causilo_fullfit_d02/full_fit_probabilities.csv"
            assert sha256(file) == "ad2336985d9be6b002152e9006bfce8775b4e5c30d8b86152225ab021507df7b"
            first_fit = pd.read_csv(file)
            np.testing.assert_array_equal(first_fit.PassengerId, ids[q])
            first[q] = first_fit.probability
            with np.load(ART / "causilo_seed17771_d02/fullfit.npz") as z:
                for k, v in dict(train=t, ids=ids[q], seed=SEEDS[1]).items():
                    np.testing.assert_array_equal(z[k], v)
                second[q] = z["probability"]
        else:
            t, q = rows(g, n, j)
            assert np.all(folds[q] < 0)
            folds[q] = j
            with np.load(ART / f"replication_d14/fold{j}.npz") as z:
                np.testing.assert_array_equal(z["ids"], ids[q])
                short[q] = z["pred"][3]
            for seed, out in zip(SEEDS, (first, second), strict=True):
                with np.load(path(j, seed)) as z:
                    for k, v in dict(t=t, q=q, ids=ids[q], labels=y[t], weights=WEIGHT, seed=seed).items():
                        np.testing.assert_array_equal(z[k], v)
                    out[q] = z["p"]
                    peaks.append(float(z["peak_mib"]))
        assert not np.intersect1d(g[t], g[q]).size
        dist, route = distances(x, t, q)
        for c in range(6):
            use = np.sort(t[np.argsort(dist[:, c], kind="stable")[:2048]])
            ask = q[route == c]
            src = (
                REGION / f"full_cluster{c}.npz"
                if j == "full"
                else ART / f"replication_d14/regional_{j}_{c}.npz"
            )
            with np.load(src) as z:
                np.testing.assert_array_equal(z["train"], use)
                np.testing.assert_array_equal(z["query"], ask)
                assert np.isnan(regional[ask]).all()
                regional[ask] = z["p"]
        tag = "full" if j == "full" else f"fresh{j}"
        with np.load(ART / f"roster_cells_d14/{tag}.npz") as z:
            for k, v in dict(
                t=t, q=q, ids=ids[q], train_cell=cell[t], cell=cell[q], labels=y[t], weights=WEIGHT
            ).items():
                np.testing.assert_array_equal(z[k], v)
            ranked[q] = z["pred"][1]
    assert np.all(folds >= 0)
    for p in (short, first, second, regional, ranked):
        assert np.all((p > 0) & (p < 1))
    return (
        folds,
        peaks,
        dict(limited=short, seed441=first, seed17771=second, pair=(first + second) / 2),
        regional,
        ranked,
    )


def run():
    x, y, g, ids = load_manifest()
    cell, _ = profiles(x, g)
    n = len(y)
    folds, peaks, views, regional, ranked = predictions(x, ids, y, g, cell)
    shifts = deltas(ids, y, g, cell)[0]["fresh"]
    report = dict(
        train=n,
        test=len(ids) - n,
        orders=int(len(np.unique(g[:n]))),
        old_reserve=history(ids, y, g),
        design="Random permutation of unique booking numbers, seed 20261214, modulo four. Each outer train set is the exact complement of its query. Recompute six unsupervised regional supports on each fold and on full training, checking the original IDs. The 27-field ranked fit is used on Earth payers only. Every CatBoost shift uses the same four folds. No legacy calibration or age correction.",
        interpretation="Development comparison, not an untouched sample. Context size, donor populations and partition all change relative to the original mixed-fold score. Scores across protocols do not measure a pure leakage effect.",
        peak_mib_by_fold_seed441=np.round(peaks[::2]).astype(int).tolist(),
        peak_mib_by_fold_seed17771=np.round(peaks[1::2]).astype(int).tolist(),
        rows_per_fold=np.bincount(folds).tolist(),
        results={},
    )

    def score(b, p):
        stat = stats(y, g, b, p)
        d = odds(p[:n]) - odds(b[:n])
        stat["orders"] = paired(g, y, b[:n], d)
        stat["by_fold"] = [compare(y, b, d, np.flatnonzero(folds == j))["net"] for j in range(4)]
        return stat

    for key, global_p in views.items():
        blend = (global_p + regional) / 2
        paid = np.where(cell < 2, (blend + ranked) / 2, blend)
        refined = expit(odds(paid) + shifts["small_half"])
        results = dict(
            global_correct=int(((global_p[:n] >= 0.5) == y).sum()),
            regional_correct=int(((regional[:n] >= 0.5) == y).sum()),
            equal=score(global_p, blend),
            paid=score(blend, paid),
            small_half=score(paid, refined),
        )
        report["results"][key] = results
        if key == "pair":
            full_paid, full_refined = paid, refined
        print(
            key,
            results["global_correct"],
            [(k, results[k]["correct"]) for k in ("equal", "paid", "small_half")],
        )
    assert report["results"]["limited"]["paid"]["correct"] == 7234
    paid, refined = full_paid, full_refined
    with np.load(OUT / "predictions.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        old = z["control_paid_pool"]
        np.testing.assert_allclose(paid[n:], old[n:], rtol=0, atol=1e-12)
    candidate = OUT / "charges_small_half.csv"
    check = pd.read_csv(candidate)
    np.testing.assert_array_equal(check.PassengerId, ids[n:])
    np.testing.assert_array_equal(check.Transported, refined[n:] >= 0.5)
    report["same_test_prediction"] = dict(file=str(candidate.relative_to(ROOT)), sha256=sha256(candidate))
    report["sensitivity"] = {
        k: score(paid, expit(odds(paid) + shifts[k])) for k in ("small", "wide", "constant")
    }
    report["cross_protocol"] = score(old, paid)
    np.savez_compressed(
        OUT / "aligned.npz",
        ids=ids,
        group=g,
        y=y,
        cell=cell,
        folds=folds,
        global_pair=views["pair"],
        regional=regional,
        ranked=ranked,
        paid=paid,
        refined=refined,
    )
    print(report["results"]["pair"]["small_half"])
    (REPORT / "aligned.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
