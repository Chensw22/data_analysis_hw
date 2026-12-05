"""Measure whether conditional association between total spend and allocation adds outcome evidence."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.budget_edge_density_d05.evaluate import evaluate
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from scored_context_incumbent import ART
from kaggle_workflow import sha256

OUT = ART / "receipt_conditional_joint_d05"
REPORT = ROOT / "reports" / OUT.name


def read(tag, kind, data, ids, y, t, q):
    total, frac, _, mask, _ = data
    s = t[mask[t]]
    ix = q[mask[q]]
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (("t", t), ("q", q), ("s", s), ("active", ix), ("ids", ids[ix]), ("labels", y[s])):
            np.testing.assert_array_equal(z[k], v)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        for k, values in enumerate((frac, total)):
            cuts = np.quantile(values[s], np.arange(1, 8) / 8)
            np.testing.assert_array_equal(cuts, z["cuts"][k])
            np.testing.assert_array_equal(np.searchsorted(cuts, values[ix], side="right"), z["bins"][k])
        p0, pt, ps, pts = z["binary"].transpose(1, 0, 2)
        independent = odds(pt) + odds(ps) - odds(p0)
        d = odds(pts) - independent
        joints = z["joint"]
        margs = z["marginal"]
        product = margs.prod(1)
        logratio = np.log(joints / product[:, None])
        ratio = logratio[:, :, 1] - logratio[:, :, 0]
        tlast, slast = ratio.transpose(1, 0, 2)
        agreement = shared_delta(tlast, slast)
        delta = np.stack([shared_delta(agreement, d), agreement, d, tlast, slast])
        diag = dict(
            mean_tv=z["tv"].mean(axis=(1, 2)).tolist(),
            iterations=z["iterations"].tolist(),
            swapped_fraction=float((z["train_alloc"][0] != z["train_alloc"][1]).mean()),
        )
    return ix, expit(independent), expit(independent + delta), np.log(joints.mean(1)), diag


if __name__ == "__main__":
    evaluate(
        "joint",
        read,
        OUT,
        REPORT,
        "protocol.json",
        ("shared", "two_orders", "discriminative", "budget_last", "allocation_last"),
        "rank_first_receipt_conditional_joint",
    )
