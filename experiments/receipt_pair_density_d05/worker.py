"""Learn the class-dependent registration/receipt density ratio against stratified product samples."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from catboost import CatBoostClassifier
import pandas as pd
import numpy as np
from experiments.catboost_single_missing_d03.run import CATEGORIES, FEES, SETTINGS
from experiments.lightpfn_d02.run import DESIGN, load_manifest

OUT = ROOT / "artifacts/receipt_pair_density_d05"


def donor_permutation(groups, labels, sleep, seed=773):
    rng = np.random.default_rng(seed)
    donor = np.empty(len(labels), int)
    for outcome in (0, 1):
        for state in np.unique(sleep):
            idx = np.flatnonzero((labels == outcome) & (sleep == state))
            if len(idx) == 0:
                continue
            bookings, which, sizes = np.unique(groups[idx], return_inverse=True, return_counts=True)
            shuffled = rng.permutation(len(bookings))[which]
            order = idx[np.argsort(shuffled, kind="stable")]
            max_size = int(sizes.max())
            shift = rng.integers(max_size, len(idx) - max_size + 1)
            donor[order] = np.roll(order, shift)
    np.testing.assert_array_equal(np.sort(donor), np.arange(len(labels)))
    np.testing.assert_array_equal(labels[donor], labels)
    np.testing.assert_array_equal(sleep[donor], sleep)
    assert not (groups[donor] == groups).any()
    return donor


def classifiers(train, labels, donor, columns):
    fake = train.copy()
    fake[columns] = train.iloc[donor][columns].to_numpy()
    combined = pd.concat([train, fake], ignore_index=True)
    source = np.r_[np.ones(len(train), int), np.zeros(len(train), int)]
    flips = np.random.default_rng(721).integers(2, size=len(train))
    null = source ^ np.tile(flips, 2)
    for flags in (source, null):
        target = 2 * np.tile(labels, 2) + flags
        np.testing.assert_array_equal(np.bincount(target), np.repeat(np.bincount(labels), 2))
        model = CatBoostClassifier(**(SETTINGS | dict(loss_function="MultiClass")))
        model.fit(combined, target, cat_features=[c for c in combined if c in CATEGORIES])
        np.testing.assert_array_equal(model.classes_, np.arange(4))
        yield model


def probabilities(train, labels, donor, columns, query):
    packets = [model.predict_proba(query) for model in classifiers(train, labels, donor, columns)]
    result = np.stack(packets)
    np.testing.assert_allclose(result.sum(2), 1)
    return result


def run(tags, replica=False):
    x, y, groups, ids = load_manifest()
    for c in CATEGORIES:
        x[c] = x[c].fillna("__MISSING__").astype(str)
    with np.load(DESIGN / "design.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    with np.load(ROOT / "artifacts/dec02_audit_exact_profile_donors/aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        known = z["known"]
    OUT.mkdir(exist_ok=True)
    for tag in tags:
        if tag == "full":
            t, q = np.arange(len(y)), np.arange(len(y), len(ids))
        else:
            k = int(tag[4:])
            t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        assert not np.intersect1d(groups[t], groups[q]).size
        p = OUT / (f"{tag}_second.npz" if replica else f"{tag}.npz")
        train = x.iloc[t].reset_index(drop=True)
        labels = y[t].astype(int)
        donor = donor_permutation(groups[t], labels, train.CryoSleep.to_numpy(), 1709 if replica else 773)
        if p.exists():
            with np.load(p) as z:
                for key, v in (
                    ("t", t),
                    ("q", q),
                    ("ids", ids[q]),
                    ("donors", ids[t[donor]]),
                    ("labels", labels),
                ):
                    np.testing.assert_array_equal(z[key], v)
            continue
        columns = [*FEES, "TotalPaid"]
        packets = probabilities(train, labels, donor, columns, x.iloc[q])
        temp = p.with_suffix(".tmp.npz")
        np.savez_compressed(temp, t=t, q=q, ids=ids[q], labels=labels, donors=ids[t[donor]], prob=packets)
        temp.replace(p)
        print(tag, flush=True)


if __name__ == "__main__":
    run([t for t in sys.argv[1:] if t != "--second"], replica="--second" in sys.argv)
