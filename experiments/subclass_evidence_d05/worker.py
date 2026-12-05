"""Collect genuinely held forecasts for calibrating the four within-outcome logits."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
import numpy as np
from scipy.special import logit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from experiments.catboost_single_missing_d03.run import CATEGORIES, fit
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_row_representation_d03.run import estimator

OUT = ROOT / "artifacts/subclass_evidence_d05"


def run(tag):
    x, y, ids, t, q, s, *_ = inputs(tag)
    group = np.array([v[:4] for v in ids])
    pool = t[~np.isin(group[t], group[s])]
    order = np.random.default_rng(441).permutation(pool)
    _, first = np.unique(group[order], return_index=True)
    cal = np.sort(order[np.sort(first)[:1024]])
    assert not np.intersect1d(group[cal], group[s]).size and not np.intersect1d(group[cal], group[q]).size
    assert len(np.unique(group[cal])) == len(cal)
    ask = np.r_[cal, q]
    path = OUT / f"{tag}.npz"
    if path.exists():
        with np.load(path) as z:
            for k, v in (("context", ids[s]), ("labels", y[s]), ("cal", cal), ("q", q), ("ask", ids[ask])):
                np.testing.assert_array_equal(z[k], v)
        return
    table = x.copy()
    for col in CATEGORIES:
        table[col] = table[col].fillna("__MISSING__").astype(str)
    inner = np.full(len(s), -1)
    teacher = np.full(len(s), np.nan)
    for k, (train, val) in enumerate(
        GroupKFold(n_splits=3, shuffle=True, random_state=441).split(s, groups=group[s])
    ):
        assert not np.intersect1d(group[s[train]], group[s[val]]).size
        inner[val] = k
        teacher[val] = fit(table, y, s[train]).predict_proba(table.iloc[s[val]])[:, 1]
    assert np.isfinite(teacher).all()
    test_teacher = fit(table, y, s).predict_proba(table.iloc[ask])[:, 1]
    margin = (2 * y[s].astype(int) - 1) * logit(teacher.clip(1e-7, 1 - 1e-7))
    hard = np.zeros(len(s), bool)
    rng = np.random.default_rng(441)
    fake = hard.copy()
    for k in (0, 1):
        idx = np.flatnonzero(y[s] == k)
        hard[idx] = margin[idx] < np.median(margin[idx])
        fake[idx] = hard[rng.permutation(idx)]
    labels = np.stack([2 * y[s].astype(int) + v for v in (hard, fake)])
    np.testing.assert_array_equal(np.bincount(labels[0]), np.bincount(labels[1]))
    packets = []
    for target in (y[s].astype(int), *labels):
        m = estimator(4, False)
        m.fit(x.iloc[s], target)
        np.testing.assert_array_equal(m.classes_, np.arange(len(np.unique(target))))
        values = np.concatenate(
            [m.predict_proba(x.iloc[ask[i : i + 512]]) for i in range(0, len(ask), 512)]
        ).astype(float)
        np.testing.assert_allclose(values.sum(1), 1, atol=1e-5)
        packets.append(values)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        s=s,
        context=ids[s],
        labels=y[s],
        cal=cal,
        q=q,
        ask=ids[ask],
        inner=inner,
        support_teacher=teacher,
        teacher=test_teacher,
        encodings=labels,
        binary=packets[0][:, 1],
        joint=packets[1:],
    )
    tmp.replace(path)
    print(tag, len(cal), len(q), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        for tag in sys.argv[1:]:
            run(tag)
