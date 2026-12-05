"""Predict relative or absolute transport patterns using two labeled reference passengers."""

from itertools import permutations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from experiments.booking_subset_energy_d05.design import inputs
from kaggle_workflow import sha256
from scored_context_incumbent import ART

OUT = ART / "labeled_anchor_triples_d05"
REPORT = ROOT / "reports" / OUT.name
BITS = 1 << np.arange(3)
STATES = (np.arange(8)[:, None] & BITS) != 0
# Zero means all equal; a unique member otherwise gets an index from one to three.
REL = np.where(
    (STATES.sum(1) % 3) == 0, 0, np.argmax(STATES != np.median(STATES, axis=1)[:, None], axis=1) + 1
)


def manifest(ids):
    reg, cats, _, fees = inputs(ids)
    raw = np.nan_to_num(fees)
    _, g, size = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    total = raw.sum(1)
    x = np.column_stack(
        [
            reg,
            np.log1p(raw) / 7,
            raw > 0,
            ~np.isfinite(fees),
            raw / np.maximum(1, total[:, None]),
            np.log1p(total) / 7,
            np.log(size[g]),
        ]
    )
    strata = pd.DataFrame(dict(home=cats[:, 0], sleep=cats[:, 1], use=(raw > 0).sum(1).clip(0, 3)))
    return x, g, strata


def triples(x, g, bank, ask, seed, pairs):
    sd = x[bank].std(0).clip(0.23)
    z = x / sd
    k = min(128, len(bank))
    _, idx = cKDTree(z[bank]).query(z[ask], k=k, workers=1)
    cand = bank[idx]
    rng = np.random.default_rng(seed)
    out = []
    for r, d in zip(ask, cand, strict=True):
        d = d[g[d] != g[r]]
        _, order = np.unique(g[d], return_index=True)
        near = d[np.sort(order)[:24]]
        chosen = rng.choice(near, 2 * pairs, replace=False)
        out.append(np.column_stack([np.full(pairs, r), chosen.reshape(pairs, 2)]))
    return np.stack(out)


def pack(x, indices):
    a, b, c = x[indices].transpose(1, 0, 2)
    return np.column_stack([a, b, c, abs(a - b), abs(a - c), abs(b - c)])


def classifier(x, m, labels, indices, absolute, order):
    classes = 8 if absolute else 4
    ordered = np.take_along_axis(m, order, axis=1)
    code = np.take_along_axis(labels, order, axis=1) @ BITS
    l = code if absolute else REL[code]
    model = CatBoostClassifier(
        loss_function="MultiClass",
        iterations=210,
        depth=4,
        learning_rate=0.075,
        l2_leaf_reg=6,
        thread_count=2,
        allow_writing_files=False,
        random_seed=785,
        verbose=False,
    )
    model.fit(pack(x, ordered), l)
    np.testing.assert_array_equal(model.classes_, np.arange(classes))
    out = np.zeros((len(indices), 8))
    for perm in permutations(range(3)):
        p = model.predict_proba(pack(x, indices[:, perm]))
        lookup = STATES[:, perm] @ BITS
        out += p[:, lookup] if absolute else p[:, REL[lookup]] / 2
    out /= 6
    np.testing.assert_allclose(out.sum(1), 1, atol=1e-9)
    return out


def run(tag, ids, y, x, g, strata):
    with np.load(ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz") as z:
        t, q = z["train"], z["q"]
    assert not np.intersect1d(g[t], g[q]).size
    dest = OUT / f"{tag}.npz"
    proto = sha256(REPORT / "protocol.json")
    if dest.exists():
        with np.load(dest) as z:
            np.testing.assert_array_equal(z["q"], q)
            np.testing.assert_array_equal(z["labels"], y[t])
            assert z["protocol"].item() == proto
        return
    keys = np.random.default_rng(738).permutation(np.unique(g[t]))
    banks = [t[np.isin(g[t], k)] for k in np.array_split(keys, 2)]
    payload = {}
    laws = []
    for i, train in enumerate(banks):
        donors = banks[1 - i]
        m = triples(x, g, train, train, 877, 3).reshape(-1, 3)
        ix = triples(x, g, donors, q, 639, 4)
        assert not np.isin(ix[:, :, 1:], train).any()
        ask = ix.reshape(-1, 3)
        order = np.random.default_rng(925).random(m.shape).argsort(axis=1)
        labels = y[m].astype(int)
        fake = labels.copy()
        sham = y[train].copy()
        rng = np.random.default_rng(388)
        for bucket in strata.iloc[train].groupby(list(strata), sort=True).indices.values():
            sham[bucket] = rng.permutation(sham[bucket])
        fake[:, 1:] = sham[np.searchsorted(train, m[:, 1:])]
        arm = []
        for k in (labels, fake):
            arm.append([classifier(x, m, k, ask, ab, order).reshape(len(q), 4, 8) for ab in (False, True)])
        laws.append(arm)
        payload.update({f"train{i}": train, f"triples{i}": ix, f"anchor_labels{i}": y[ix[:, :, 1:]]})
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, t=t, q=q, ids=ids[q], labels=y[t], laws=laws, protocol=proto, **payload)
    tmp.replace(dest)
    print(tag, len(q), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        ids, y = z["ids"], z["y"]
    x, g, strata = manifest(ids)
    with threadpool_limits(2):
        for tag in sys.argv[1:]:
            run(tag, ids, y, x, g, strata)
