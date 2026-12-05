"""Combine the observed pattern likelihood with the denoising contrast for positive amounts."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.receipt_heterogeneity_d05.evaluate import evaluate, odds, shared_delta
from experiments.receipt_pair_density_d05.interaction import forecast as tree
from scored_context_incumbent import ART

FAMILY = "joint_receipt_diffusion_d05"


def forecast(tag, ids, y, t, q):
    terms = []
    for name, field in ((FAMILY, "density"), ("discrete_receipt_diffusion_d05", "ll")):
        with np.load(ART / name / f"{tag}.npz") as z:
            assert np.isin(z["t"], t).all()
            for key, val in (("q", q), ("ids", ids[q]), ("labels", y[z["t"]])):
                np.testing.assert_array_equal(z[key], val)
            terms.append(z[field])
    with np.load(ART / "receipt_pair_density_d05" / f"{tag}_factors.npz") as z:
        np.testing.assert_array_equal(z["q"], q)
        registration = z["views"][0]
    ll = terms[0] + terms[1]
    delta = (ll[:, 1] - ll[:, 0]).clip(-3, 3)
    a, b, *_ = tree(tag, ids, y, t, q)
    common = shared_delta(delta, odds(b) - odds(a))
    base = odds(registration) + ll[0, 0].clip(-12, 12)
    return expit(base), expit(base + np.stack([delta, common]))


if __name__ == "__main__":
    evaluate(
        FAMILY,
        forecast,
        ("joint", "shared"),
        dict(joint="rank_first_joint_receipt_diffusion", shared="rank_first_shared_joint_receipt_diffusion"),
        full_dependencies=(ART / "discrete_receipt_diffusion_d05/full.npz",),
    )
