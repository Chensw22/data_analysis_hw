"""Recompute the archived inner teachers and score their untouched outer queries."""

from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.catboost_single_missing_d03.run import CATEGORIES, fit
from experiments.lightpfn_d02.run import load_manifest
from kaggle_workflow import sha256


def members(tag):
    x, y, groups, ids = load_manifest()
    for col in CATEGORIES:
        x[col] = x[col].fillna("__MISSING__").astype(str)
    art = ROOT / "artifacts"
    source = art / "tabicl_support_prevalence_d04" / f"{tag}_teacher.npz"
    with (
        np.load(art / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz") as g,
        np.load(source) as ref,
    ):
        t, q = g["train"], g["q"]
        np.testing.assert_array_equal(ref["support"], ids[t])
        assert not set(groups[t]).intersection(groups[q])
        parts = []
        for k, (learn, hold) in enumerate(
            GroupKFold(n_splits=3, shuffle=True, random_state=441).split(t, groups=groups[t])
        ):
            np.testing.assert_array_equal(np.flatnonzero(ref["inner"] == k), hold)
            assert not set(groups[t[learn]]).intersection(groups[t[hold]])
            model = fit(x, y, t[learn])
            np.testing.assert_allclose(
                model.predict_proba(x.iloc[t[hold]])[:, 1], ref["scores"][hold], atol=1e-10, rtol=0
            )
            parts.append(model.predict_proba(x.iloc[q])[:, 1])
    return q, ids[q], source, np.stack(parts)


def main(tag):
    q, passengers, source, parts = members(tag)
    path = ROOT / "artifacts/lookahead_boost_d05" / f"{tag}_held_teacher.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, q=q, ids=passengers, source=sha256(source), p=np.mean(parts, axis=0))
    tmp.replace(path)


if __name__ == "__main__":
    main(sys.argv[1])
