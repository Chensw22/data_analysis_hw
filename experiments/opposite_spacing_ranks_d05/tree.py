"""Validate class-exclusion distances on an offset learned from the same disjoint donor bookings."""

from functools import partial
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.local_receipt_geometry_d05.run import ART, PRIOR, main
from experiments.opposite_spacing_ranks_d05.run import exclusion

OUT = ART / "tree_opposite_spacing_d05"


def fit_offset(tag):
    from experiments.catboost_single_missing_d03.run import CATEGORIES, fit, load_manifest

    x, y, groups, ids = load_manifest()
    for col in CATEGORIES:
        x[col] = x[col].fillna("__MISSING__").astype(str)
    idx = pd.Index(ids)
    with np.load(PRIOR / f"{tag}.npz") as packet:
        donor = idx.get_indexer(packet["donors"])
        ask = idx.get_indexer(np.r_[packet["calibration"], packet["readout"], packet["ids"]])
    assert np.r_[donor, ask].min() >= 0 and len(np.unique(groups[donor])) == len(donor)
    assert not np.isin(groups[ask], groups[donor]).any()
    teacher = fit(x, y, donor)
    pred = teacher.predict_proba(x.iloc[ask])[:, 1]
    path = OUT / f"{tag}_teacher.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, ids=ids[ask], train=ids[donor], labels=y[donor], p=pred)
    tmp.replace(path)


def teacher_offset(tag, ids, y, donor, ask):
    path = OUT / f"{tag}_teacher.npz"
    if not path.exists():
        subprocess.run([str(ROOT / ".venv-tabpfn/bin/python"), "-Bu", __file__, tag], check=True)
    with np.load(path) as z:
        for k, v in (("ids", ids[ask]), ("train", ids[donor]), ("labels", y[donor])):
            np.testing.assert_array_equal(z[k], v)
        p = z["p"]
    assert np.isfinite(p).all() and np.all((p > 0) & (p < 1))
    return logit(p)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        fit_offset(sys.argv[1])
    else:
        with threadpool_limits(1):
            main(
                measure=None,
                out=OUT,
                donor_offset=teacher_offset,
                calibrators=(partial(exclusion, real=True), partial(exclusion, real=False)),
                version="rank_first_tree_opposite_spacing",
                control="calibration with displaced class membership",
                method="Use the same class-exclusion and ordinary spacing ranks with an independently fitted CatBoost probability as readout offset. The teacher sees exactly the same one representative per donor booking as the 32-neighbor voting offset, and no calibration, readout or outer-query booking. Both roles and all three native arms use identical teacher predictions. Transfer the change from the within-class radial tree readout to the augmented class-exclusion tree readout; the matched calibration arm displaces class membership at fixed planet and sleep. The original scored 32-donor radial probabilities are separately reproduced in both roles.",
            )
