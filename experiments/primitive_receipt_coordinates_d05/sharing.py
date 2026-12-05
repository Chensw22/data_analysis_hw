"""Share a single outcome model across disjoint balanced sets of invertible receipt partitions."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from experiments.primitive_receipt_coordinates_d05.worker import (
    OUT,
    REPORT,
    PAIRS,
    coordinates,
    load_manifest,
    CATEGORIES,
    FEES,
    sha256,
)
from experiments.budget_edge_density_d05.worker import SETTINGS, clf

CYCLE = {(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)}


def run(tag):
    x, y, g, ids = load_manifest()
    raw = x[FEES].to_numpy(float)
    valid = np.isfinite(raw).all(1) & (raw > 0).any(1)
    bills = np.where(valid[:, None], raw, 0).astype(int)
    src = OUT / f"{tag}_tree.npz"
    with np.load(src) as z:
        t, q, s, ix = (z[k] for k in ("t", "q", "s", "active"))
        np.testing.assert_array_equal(ids[ix], z["ids"])
        np.testing.assert_array_equal(y[s], z["labels"])
        original = dict(zip(z["names"].tolist(), z["p"], strict=True))
    assert not np.intersect1d(g[t], g[q]).size
    dest = OUT / f"{tag}_sharing.npz"
    if dest.exists():
        with np.load(dest) as z:
            assert z["source"].item() == sha256(src)
        return
    reg = x.drop(columns=FEES).copy()
    for c in FEES:
        reg["Used" + c] = (x[c] > 0).astype(int)
    for c in CATEGORIES:
        reg[c] = reg[c].fillna("__MISSING__").astype(str)
    independent = []
    pooled = []
    perms = []
    for idx, _ in enumerate(PAIRS):
        rng = np.random.default_rng(691 + idx)
        while True:
            perm = rng.permutation(5)
            if (perm != np.arange(5)).all():
                break
        perms.append(perm)
    for selected in ([p for p in PAIRS if p in CYCLE], [p for p in PAIRS if p not in CYCLE]):
        np.testing.assert_array_equal(np.bincount(np.array(selected).ravel()), np.full(5, 2))
        independent_arm = []
        joint_arm = []
        for scrambled in (False, True):
            train = []
            query = []
            single = []
            for pair in selected:
                units, scales = coordinates(bills, [[i for i in range(5) if i not in pair], list(pair)])
                name = "pair_" + "".join(map(str, pair))
                order = perms[PAIRS.index(pair)] if scrambled else np.arange(5)
                df = reg.copy()
                for j, c in enumerate(FEES):
                    df[c] = np.log1p(units[:, order[j]])
                for j, v in enumerate(scales):
                    df[f"ChargeDivisor{j}"] = np.log1p(v)
                single.append(
                    clf(df.iloc[s], y[s]).predict_proba(df.iloc[ix])[:, 1] if scrambled else original[name]
                )
                df["ReceiptPartition"] = name
                train.append(df.iloc[s])
                query.append(df.iloc[ix])
            xx = pd.concat(train, ignore_index=True)
            yy = np.tile(y[s], len(selected))
            model = CatBoostClassifier(**SETTINGS)
            model.fit(
                xx,
                yy,
                sample_weight=np.full(len(yy), 1 / len(selected)),
                cat_features=[c for c in xx if c in CATEGORIES or c == "ReceiptPartition"],
            )
            pp = model.predict_proba(pd.concat(query, ignore_index=True))[:, 1].reshape(
                len(selected), len(ix)
            )
            independent_arm.append(single)
            joint_arm.append(pp)
        independent.append(independent_arm)
        pooled.append(joint_arm)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        s=s,
        active=ix,
        ids=ids[ix],
        labels=y[s],
        independent=independent,
        pooled=pooled,
        permutations=perms,
        source=sha256(src),
        protocol=sha256(REPORT / "sharing_protocol.json"),
    )
    tmp.replace(dest)
    print(tag, len(ix), flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        run(tag)
