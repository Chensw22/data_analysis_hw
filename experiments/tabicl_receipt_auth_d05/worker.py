"""Classify the joint transport and receipt-authenticity label using a fixed TabICL context."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from experiments.catboost_single_missing_d03.run import FEES
from experiments.receipt_pair_density_d05.worker import donor_permutation
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_row_representation_d03.run import estimator

OUT = ROOT / "artifacts/tabicl_receipt_auth_d05"


def predict(table, labels, x, q):
    model = estimator(4, False)
    model.fit(table, labels)
    np.testing.assert_array_equal(model.classes_, np.unique(labels))
    p = np.concatenate([model.predict_proba(x.iloc[q[i : i + 512]]) for i in range(0, len(q), 512)]).astype(
        float
    )
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    return p


def worker(tag, binary=False):
    x, y, ids, t, q, anchor, *_ = inputs(tag)
    groups = np.array([v[:4] for v in ids])
    sleep = x.CryoSleep.fillna("__MISSING__").astype(str).to_numpy()
    strata = np.char.add(y[anchor].astype(int).astype(str), sleep[anchor].astype(str))
    s, _ = train_test_split(anchor, train_size=1024, random_state=553, stratify=strata)
    s = np.sort(s)
    labels = y[s].astype(int)
    donor = donor_permutation(groups[s], labels, sleep[s], 773)
    assert not np.intersect1d(groups[s], groups[q]).size
    target = OUT / (f"{tag}_binary.npz" if binary else f"{tag}.npz")
    if target.exists():
        with np.load(target) as z:
            for key, v in (
                ("s", s),
                ("labels", labels),
                ("donors", ids[s[donor]]),
                ("q", q),
                ("ids", ids[q]),
            ):
                np.testing.assert_array_equal(z[key], v)
        return
    columns = [*FEES, "TotalPaid"]
    genuine = x.iloc[s].reset_index(drop=True)
    synthetic = genuine.copy()
    synthetic[columns] = genuine.iloc[donor][columns].to_numpy()
    order = np.random.default_rng(913).permutation(2 * len(s))
    table = pd.concat([genuine, synthetic], ignore_index=True).iloc[order]
    truth = np.r_[np.ones(len(s), int), np.zeros(len(s), int)]
    fake = truth ^ np.tile(np.random.default_rng(721).integers(2, size=len(s)), 2)
    out = []
    if binary:
        with np.load(OUT / f"{tag}.npz") as z:
            for key, v in (("s", s), ("q", q), ("labels", labels), ("donors", ids[s[donor]])):
                np.testing.assert_array_equal(z[key], v)
        out = [predict(genuine, labels, x, q)[:, 1], predict(table, np.tile(labels, 2)[order], x, q)[:, 1]]
    else:
        for source in (truth, fake):
            training = (2 * np.tile(labels, 2) + source)[order]
            np.testing.assert_array_equal(np.bincount(training), np.repeat(np.bincount(labels), 2))
            out.append(predict(table, training, x, q))
    temp = target.with_suffix(".tmp.npz")
    np.savez_compressed(temp, s=s, labels=labels, donors=ids[s[donor]], q=q, ids=ids[q], prob=out)
    temp.replace(target)
    print(tag, len(q), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        for tag in [t for t in sys.argv[1:] if t != "--binary"]:
            worker(tag, binary="--binary" in sys.argv)
