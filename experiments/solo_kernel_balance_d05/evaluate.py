"""Compare two independent kernels and evaluate overlap with held singletons."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from kaggle_workflow import sha256
from scored_context_incumbent import ART
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.solo_domain_transport_d05.evaluate import run as evaluate

OUT = ART / "solo_kernel_balance_d05"
REPORT = ROOT / "reports" / OUT.name


def read(tag, kind, ids, y, t, q, size):
    with np.load(OUT / f"{tag}.npz") as z:
        assert z["source"].item() == sha256(ART / "solo_domain_transport_d05" / f"{tag}.npz")
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        ix = q[size[q] == 1]
        for k, v in (("t", t), ("q", q), ("active", ix), ("labels", y[t]), ("ids", ids[ix])):
            np.testing.assert_array_equal(z[k], v)
        scores, w, d = z["scores"], z["weights"], z["outer_balance"]
    assert np.isfinite(scores).all()
    for c in (0, 1):
        src = (size[t] > 1) & (y[t] == c)
        target = (size[t] == 1) & (y[t] == c)
        np.testing.assert_allclose(w[:, :, src].sum(2), target.sum(), atol=1e-8)
    p = odds(scores)
    baseline = expit(p[:, 0].mean(0))
    shifts = p[:, 1:] - p[:, :1]
    moves = np.concatenate([shared_delta(*shifts)[None], shifts])
    diagnostics = dict()
    if tag != "full":
        assert np.isfinite(d).all()
        diagnostics["held_feature_mean_distance_by_map_arm_outcome"] = d.tolist()
    grouped = w[:, :, size[t] > 1]
    diagnostics["effective_group_rows_by_map_and_arm"] = (grouped.sum(2) ** 2 / (grouped**2).sum(2)).tolist()
    return ix, baseline, expit(odds(baseline) + moves), diagnostics


if __name__ == "__main__":
    evaluate(
        "kernel",
        reader=read,
        out=OUT,
        report_dir=REPORT,
        variant=("", "protocol.json", "rank_first_solo_entropy_balance", ("shared", "kernel_a", "kernel_b")),
    )
