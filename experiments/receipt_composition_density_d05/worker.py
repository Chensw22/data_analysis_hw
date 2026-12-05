"""Fit outcome and real-versus-product models on complete, positive receipt compositions."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.catboost_single_missing_d03.run import CATEGORIES, FEES, fit
from experiments.lightpfn_d02.run import DESIGN, load_manifest
from experiments.receipt_pair_density_d05.worker import donor_permutation, probabilities

OUT = ROOT / "artifacts/receipt_composition_density_d05"


def run(tags):
    x, y, g, ids = load_manifest()
    for c in CATEGORIES:
        x[c] = x[c].fillna("__MISSING__").astype(str)
    total = x.TotalPaid.to_numpy()
    valid = np.isfinite(total) & (total > 0)
    shares = [f"{c}Share" for c in FEES]
    x[shares] = x[FEES].div(x.TotalPaid.where(valid), axis=0).to_numpy()
    np.testing.assert_allclose(x.loc[valid, shares].sum(axis=1), 1)
    x = x.drop(columns=FEES)
    with (
        np.load(DESIGN / "design.npz") as z,
        np.load(ROOT / "artifacts/dec02_audit_exact_profile_donors/aligned.npz") as known,
    ):
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(known["ids"], ids)
        f, r, held = z["folds"][0, : len(y)], z["reserved"][: len(y)], known["known"]
    OUT.mkdir(exist_ok=True)
    for tag in tags:
        if tag == "full":
            t, q = np.arange(len(y)), np.arange(len(y), len(ids))
        else:
            k = int(tag[4:])
            t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(held & (f == k))
        assert not np.intersect1d(g[t], g[q]).size
        t, asked = t[valid[t]], q[valid[q]]
        cuts = np.quantile(total[t], [0.25, 0.5, 0.75])
        bins = np.digitize(total, cuts)
        x["Quartile"] = bins
        donors = donor_permutation(g[t], y[t], bins[t])
        file = OUT / f"{tag}.npz"
        if file.exists():
            with np.load(file) as z:
                for key, v in (
                    ("t", t),
                    ("q", q),
                    ("ask", asked),
                    ("donors", ids[t[donors]]),
                    ("cuts", cuts),
                ):
                    np.testing.assert_array_equal(z[key], v)
            continue
        reg = x.drop(columns=shares)
        receipt = x[[*shares, "Quartile"]]
        prior = np.full(len(asked), np.nan)
        for k in np.unique(bins[asked]):
            ix = t[bins[t] == k]
            prior[bins[asked] == k] = (y[ix].sum() + 0.5) / (len(ix) + 1)
        views = [fit(v, y, t).predict_proba(v.iloc[asked])[:, 1] for v in (reg, receipt, x)]
        raw = probabilities(x.iloc[t].reset_index(drop=True), y[t], donors, shares, x.iloc[asked])
        temp = file.with_suffix(".tmp.npz")
        np.savez_compressed(
            temp,
            t=t,
            labels=y[t],
            q=q,
            ask=asked,
            ids=ids[q],
            cuts=cuts,
            donors=ids[t[donors]],
            views=views,
            prior=prior,
            prob=raw,
        )
        temp.replace(file)
        print(tag, len(t), len(asked), flush=True)


if __name__ == "__main__":
    run(sys.argv[1:])
