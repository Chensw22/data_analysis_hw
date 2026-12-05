"""Compare reversible integer coordinate systems over the same signed passenger outcomes."""

from itertools import combinations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from experiments.budget_edge_density_d05.worker import ART, FEES, CATEGORIES, clf
from experiments.lightpfn_d02.run import load_manifest
from experiments.tabicl_receipt_auth_d05.worker import predict
from kaggle_workflow import sha256

OUT = ART / "primitive_receipt_coordinates_d05"
REPORT = ROOT / "reports" / OUT.name
PHYSICAL = (1, 2)
CONTROL = (0, 1)
PAIRS = list(combinations(range(5), 2))


def coordinates(bills, blocks):
    units = np.zeros_like(bills)
    scales = []
    for cols in blocks:
        part = bills[:, cols]
        common = np.gcd.reduce(part, axis=1)
        nonzero = common > 0
        units[:, cols] = part // np.maximum(1, common[:, None])
        np.testing.assert_array_equal(units[:, cols] * common[:, None], part)
        np.testing.assert_array_equal(np.gcd.reduce(units[nonzero][:, cols], axis=1), np.ones(nonzero.sum()))
        scales.append(common)
    return units, scales


def run(tag, family):
    x, y, g, ids = load_manifest()
    fees = x[FEES].to_numpy(float)
    valid = np.isfinite(fees).all(1) & (fees > 0).any(1)
    bills = np.where(valid[:, None], fees, 0).astype(int)
    np.testing.assert_array_equal(bills[valid], fees[valid])
    reg = x.drop(columns=FEES).copy()
    for c in FEES:
        reg["Used" + c] = (x[c] > 0).astype(int)
    for c in CATEGORIES:
        reg[c] = (
            reg[c].fillna("__MISSING__").astype(str)
            if family == "tree"
            else reg[c].astype(object).where(reg[c].notna(), np.nan)
        )
    with np.load(ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz") as z:
        t, q = z["train"], z["q"]
        np.testing.assert_array_equal(z["ids"], ids[q])
    pool = t[valid[t]]
    ix = q[valid[q]]
    s = (
        pool
        if family == "tree"
        else np.sort(np.random.default_rng(334).choice(pool, size=2048, replace=False))
    )
    assert not np.intersect1d(g[t], g[q]).size
    pairs = PAIRS if family == "tree" else [PHYSICAL, CONTROL]
    names = ["raw", "global", *["pair_" + "".join(map(str, p)) for p in pairs]]
    dest = OUT / f"{tag}_{family}.npz"
    if dest.exists():
        with np.load(dest) as z:
            np.testing.assert_array_equal(z["ids"], ids[ix])
            np.testing.assert_array_equal(z["names"], names)
            assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        return
    predictions = []
    for i, name in enumerate(names):
        table = reg.copy()
        if name == "raw":
            units, scales = bills, []
        else:
            if name == "global":
                blocks = [list(range(5))]
            else:
                pair = pairs[i - 2]
                blocks = [[j for j in range(5) if j not in pair], list(pair)]
            units, scales = coordinates(bills, blocks)
        for j, c in enumerate(FEES):
            table[c] = np.log1p(units[:, j])
        for j, scale in enumerate(scales):
            table[f"ChargeDivisor{j}"] = np.log1p(scale)
        pred = (
            clf(table.iloc[s], y[s]).predict_proba(table.iloc[ix])[:, 1]
            if family == "tree"
            else predict(table.iloc[s], y[s], table, ix)[:, 1]
        )
        predictions.append(pred)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        s=s,
        context=ids[s],
        labels=y[s],
        active=ix,
        ids=ids[ix],
        names=names,
        p=predictions,
        protocol=sha256(REPORT / "protocol.json"),
    )
    tmp.replace(dest)
    print(tag, family, len(ix), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        for tag in sys.argv[2:]:
            run(tag, sys.argv[1])
