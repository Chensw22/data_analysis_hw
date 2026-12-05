"""Estimate the dependence between a target passenger and the observed attributes of their companions."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments.catboost_single_missing_d03.run import CATEGORIES, FEES, fit
from experiments.lightpfn_d02.run import DESIGN, load_manifest
from experiments.receipt_pair_density_d05.worker import donor_permutation, probabilities

OUT = ROOT / "artifacts/companion_authenticity_d05"


def profile(x, g):
    fields = {}
    for name in FEES:
        v = x[name].to_numpy(float)
        fields[name + "_log"] = np.log1p(v)
        fields[name + "_used"] = np.where(np.isfinite(v), v > 0, np.nan)
        fields[name + "_missing"] = ~np.isfinite(v)
    age = x.Age.to_numpy(float)
    fields.update(age=age, child=np.where(np.isfinite(age), age < 13, np.nan))
    for name in ("CryoSleep", "VIP", "Destination"):
        cat = x[name].astype("string")
        for val in sorted(cat.dropna().unique()):
            fields[name + "_" + str(val)] = cat.eq(val).to_numpy(dtype=float, na_value=np.nan)
    values = pd.DataFrame(fields, dtype=float)
    counts = values.notna().groupby(g).transform("sum") - values.notna()
    sums = values.fillna(0).groupby(g).transform("sum") - values.fillna(0)
    return (sums / counts.where(counts > 0)).add_prefix("peer_")


def run(tags):
    x, y, g, ids = load_manifest()
    peers = profile(x, g)
    target = x.copy()
    for name in CATEGORIES:
        target[name] = target[name].fillna("__MISSING__").astype(str)
    size = target.BookingSize.to_numpy()
    tier = np.minimum(size, 4)
    strata = target.HomePlanet.astype(str).str.cat(pd.Series(tier).astype(str), sep="/").to_numpy()
    companion = peers.copy()
    companion["HomePlanet"] = target.HomePlanet
    companion["SizeTier"] = tier
    joint = pd.concat([target, peers], axis=1)
    with (
        np.load(DESIGN / "design.npz") as z,
        np.load(ROOT / "artifacts/dec02_audit_exact_profile_donors/aligned.npz") as a,
    ):
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(a["ids"], ids)
        f, r, known = z["folds"][0, : len(y)], z["reserved"][: len(y)], a["known"]
    OUT.mkdir(exist_ok=True)
    for tag in tags:
        if tag == "full":
            t, q = np.arange(len(y)), np.arange(len(y), len(ids))
        else:
            k = int(tag[4:])
            t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        assert not np.intersect1d(g[t], g[q]).size
        t = t[size[t] > 1]
        active = q[size[q] > 1]
        good = np.zeros(len(t), bool)
        for c in (0, 1):
            for st in np.unique(strata[t]):
                ix = np.flatnonzero((y[t] == c) & (strata[t] == st))
                if len(ix):
                    freq = np.unique(g[t[ix]], return_counts=True)[1]
                    good[ix] = freq.max() * 2 <= len(ix)
        eligible = t[good]
        donors = donor_permutation(g[eligible], y[eligible], strata[eligible], 545)
        file = OUT / f"{tag}.npz"
        if file.exists():
            with np.load(file) as z:
                for key, val in (
                    ("q", q),
                    ("ids", ids[q]),
                    ("support", eligible),
                    ("donors", ids[eligible[donors]]),
                ):
                    np.testing.assert_array_equal(z[key], val)
            continue
        prior = np.empty(len(active))
        for st in np.unique(strata[active]):
            sub = eligible[strata[eligible] == st]
            prior[strata[active] == st] = (y[sub].sum() + 0.5) / (len(sub) + 1)
        views = [fit(v, y, eligible).predict_proba(v.iloc[active])[:, 1] for v in (target, companion, joint)]
        prob = probabilities(
            joint.iloc[eligible].reset_index(drop=True),
            y[eligible],
            donors,
            list(peers.columns),
            joint.iloc[active],
        )
        tmp = file.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            support=eligible,
            labels=y[eligible],
            donors=ids[eligible[donors]],
            q=q,
            ids=ids[q],
            active=active,
            prior=prior,
            views=views,
            prob=prob,
            omitted=len(t) - len(eligible),
        )
        tmp.replace(file)
        print(tag, len(eligible), len(active), flush=True)


if __name__ == "__main__":
    run(sys.argv[1:])
