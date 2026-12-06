"""Decode a shared exception target under two observable passenger rules."""

import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.catboost_single_missing_d03.run import CATEGORIES, FEES, fit
from kaggle_workflow import sha256

ART = ROOT / "artifacts"
OUT = ART / "receipt_exception_d05"


def rules(x):
    return {
        "receipt": ~(x[FEES].to_numpy(float) > 0).any(axis=1),
        "sleep": x.CryoSleep.eq("True").fillna(False).to_numpy(bool),
    }


def write(tag, family, ids, t, q, p, source):
    assert all(
        v.shape == q.shape and np.isfinite(v).all() and ((0 <= v) & (v <= 1)).all() for v in p.values()
    )
    path = OUT / f"{tag}_{family}.npz"
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, ids=ids[q], train=ids[t], q=q, source=source, **p)
    temp.replace(path)
    print(tag, family, len(t), len(q), flush=True)


def run(tag, family):
    from experiments.tabicl_hierarchical_regions_d04.worker import inputs

    x, y, ids, t, q, anchor, _, _, source = inputs(tag)
    gates = rules(x)
    y_bin = {key: np.logical_xor(y, gate[: len(y)]).astype(int) for key, gate in gates.items()}
    if family == "tree":
        for c in CATEGORIES:
            x[c] = x[c].fillna("__MISSING__").astype(str)
        p = {"direct": fit(x, y, t).predict_proba(x.iloc[q])[:, 1]}
        for key, gate in gates.items():
            raw = fit(x, y_bin[key], t).predict_proba(x.iloc[q])[:, 1]
            p[key] = np.where(gate[q], 1 - raw, raw)
        separate = np.empty(len(q))
        for flag in (False, True):
            gate = gates["receipt"]
            mask = gate[q] == flag
            separate[mask] = fit(x, y, t[gate[t] == flag]).predict_proba(x.iloc[q[mask]])[:, 1]
        p["separate"] = separate
        write(tag, family, ids, t, q, p, source)
        return
    from experiments.tabicl_nested_reliability_d04.run import native

    geom = ART / "tabicl_label_sensitive_distance_d04" / f"{tag}_geometry.npz"
    with np.load(geom) as z:
        for key, expected in (("train", t), ("q", q), ("anchor", anchor)):
            np.testing.assert_array_equal(z[key], expected)
        supports, assignment = z["supports"][0], z["assignments"][0]
    from experiments.tabicl_class_name_geometry_d04.compare_scored import CONTROL, region_scores

    regional = region_scores(CONTROL, tag, 0, ids, y, q)
    ordinary = ART / "tabicl_four_view_d03" / f"{tag}_ordinary.npz"
    with np.load(ordinary) as z:
        from experiments.tabicl_cluster_context_d02.four_members import PREVIOUS

        assert z["source_hash"].item() == sha256(PREVIOUS / f"{tag}_ordinary.npz")
        np.testing.assert_array_equal(q, z["query"])
        base = z["p"]
    for key, gate in gates.items():
        labels = y_bin[key]

        def encoded(name, s, query):
            assert np.isin(s, t).all()
            raw = native(OUT / f"{tag}_{key}_{name}.npz", x, labels, ids, s, query)
            return np.where(gate[query], 1 - raw, raw)

        ordinary_new = encoded("common", anchor, q)
        regional_new = np.full(len(q), np.nan)
        for c, s in enumerate(supports):
            mask = assignment == c
            regional_new[mask] = encoded(f"region{c}", s, q[mask])
        write(
            tag,
            family + "_" + key,
            ids,
            t,
            q,
            dict(ordinary=base, regional=regional, ordinary_new=ordinary_new, regional_new=regional_new),
            sha256(geom),
        )


if __name__ == "__main__":
    import torch

    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        for tag in sys.argv[2:]:
            run(tag, sys.argv[1])
