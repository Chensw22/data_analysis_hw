"""Collect calibration forecasts on a second disjoint set of 1024 bookings."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.catboost_single_missing_d03.run import CATEGORIES, fit
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_row_representation_d03.run import estimator
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/subclass_evidence_d05"


def collect(tag):
    src = OUT / f"{tag}.npz"
    dest = OUT / f"{tag}_second.npz"
    x, y, ids, t, q, s, *_ = inputs(tag)
    group = np.array([v[:4] for v in ids])
    order = np.random.default_rng(441).permutation(t[~np.isin(group[t], group[s])])
    _, first = np.unique(group[order], return_index=True)
    people = order[np.sort(first)]
    cal = np.sort(people[1024:2048])
    assert len(cal) == 1024
    with np.load(src) as z:
        first_cal = z["cal"]
        np.testing.assert_array_equal(first_cal, np.sort(people[:1024]))
        np.testing.assert_array_equal(z["context"], ids[s])
        np.testing.assert_array_equal(z["labels"], y[s])
        np.testing.assert_array_equal(z["q"], q)
        enc = z["encodings"]
        old = [z["binary"][len(first_cal) :], *z["joint"][:, len(first_cal) :]]
        old_teacher = z["teacher"][len(first_cal) :]
    untouched = np.r_[s, q, first_cal]
    assert not np.intersect1d(group[cal], group[untouched]).size
    if dest.exists():
        with np.load(dest) as z:
            assert z["source"].item() == sha256(src)
            np.testing.assert_array_equal(z["cal"], cal)
        return
    probe = np.linspace(0, len(q) - 1, 25, dtype=int)
    ask = np.r_[cal, q[probe]]
    table = x.copy()
    for col in CATEGORIES:
        table[col] = table[col].fillna("__MISSING__").astype(str)
    h = fit(table, y, s).predict_proba(table.iloc[ask])[:, 1]
    np.testing.assert_allclose(h[len(cal) :], old_teacher[probe], rtol=0, atol=1e-10)
    collected = []
    errors = []
    for i, target in enumerate((y[s].astype(int), *enc)):
        model = estimator(4, False)
        model.fit(x.iloc[s], target)
        out = np.concatenate(
            [model.predict_proba(x.iloc[ask[j : j + 512]]) for j in range(0, len(ask), 512)]
        ).astype(float)
        out = out[:, 1] if i == 0 else out
        error = float(np.abs(out[len(cal) :] - old[i][probe]).max())
        np.testing.assert_allclose(out[len(cal) :], old[i][probe], atol=2e-5, rtol=1e-5)
        errors.append(error)
        collected.append(np.concatenate([out[: len(cal)], old[i]], axis=0))
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        s=s,
        context=ids[s],
        labels=y[s],
        cal=cal,
        q=q,
        ask=ids[np.r_[cal, q]],
        teacher=np.r_[h[: len(cal)], old_teacher],
        binary=collected[0],
        joint=collected[1:],
        source=sha256(src),
        probe_max=errors,
    )
    tmp.replace(dest)
    print(tag, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        for tag in sys.argv[1:]:
            collect(tag)
