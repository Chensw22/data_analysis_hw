"""Predict held outcomes from registration, receipt plus sleep, and their joint observation."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.catboost_single_missing_d03.run import fit, CATEGORIES, FEES
from experiments.lightpfn_d02.run import load_manifest, DESIGN

OUT = ROOT / "artifacts/receipt_pair_density_d05"


def run(tags):
    x, y, g, ids = load_manifest()
    for col in CATEGORIES:
        x[col] = x[col].fillna("__MISSING__").astype(str)
    with np.load(DESIGN / "design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    with np.load(ROOT / "artifacts/dec02_audit_exact_profile_donors/aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        known = z["known"]
    fees = [*FEES, "TotalPaid"]
    for tag in tags:
        if tag == "full":
            t, q = np.arange(len(y)), np.arange(len(y), len(ids))
        else:
            k = int(tag[4:])
            t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        assert not np.intersect1d(g[t], g[q]).size
        path = OUT / f"{tag}_factors.npz"
        if path.exists():
            with np.load(path) as z:
                np.testing.assert_array_equal(z["t"], t)
                np.testing.assert_array_equal(z["q"], q)
                np.testing.assert_array_equal(z["labels"], y[t])
            continue
        sleep = x.CryoSleep.to_numpy()
        prior = np.full(len(q), np.nan)
        for key in np.unique(sleep[q]):
            local = t[sleep[t] == key]
            prior[sleep[q] == key] = (y[local].sum() + 0.5) / (len(local) + 1)
        values = []
        for view in (x.drop(columns=fees), x[["CryoSleep", *fees]], x):
            model = fit(view, y, t)
            values.append(model.predict_proba(view.iloc[q])[:, 1])
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, t=t, q=q, ids=ids[q], labels=y[t], sleep=prior, views=values)
        temp.replace(path)
        print(tag, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    run(sys.argv[1:])
