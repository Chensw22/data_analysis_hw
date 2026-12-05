"""Compare the original untied weights across both runtime versions on identical held bookings."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
sys.path[:0] = [str(ART / "tabloop_runtime_d05"), str(ROOT)]
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from tabicl import TabICLClassifier
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_cluster_context_d02.four_members import WEIGHT
from kaggle_workflow import sha256


def control(tag):
    x, y, ids, t, q, anchor, *_ = inputs(tag)
    model = TabICLClassifier(
        model_path=WEIGHT,
        allow_auto_download=False,
        n_estimators=4,
        device="cpu",
        batch_size=1,
        random_state=441,
        n_jobs=1,
        kv_cache=False,
        use_amp=False,
        use_fa3=False,
    )
    model.fit(x.iloc[anchor], y[anchor])
    assert len(model.model_.icl_predictor.tf_icl.blocks) == 12
    p = np.concatenate(
        [model.predict_proba(x.iloc[q[i : i + 512]])[:, 1] for i in range(0, len(q), 512)]
    ).astype(float)
    original = ART / "tabicl_four_view_d03" / f"{tag}_ordinary.npz"
    with np.load(original) as z:
        np.testing.assert_array_equal(z["query"], q)
        before = z["p"]
    np.savez_compressed(
        ART / "tabloop_d05" / f"{tag}_original.npz", ids=ids[q], p=p, original=sha256(original)
    )
    return dict(
        rows=len(q),
        max_abs=float(np.abs(p - before).max()),
        mean_abs=float(np.abs(p - before).mean()),
        hard_differences=int(((p >= 0.5) != (before >= 0.5)).sum()),
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert sha256(WEIGHT) == "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
    with threadpool_limits(2):
        result = {tag: control(tag) for tag in ("fold4", "fold0")}
    (ROOT / "reports/tabloop_d05/runtime_control.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
