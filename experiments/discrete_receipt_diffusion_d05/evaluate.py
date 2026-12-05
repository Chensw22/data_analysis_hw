"""Transfer service-pattern log likelihood from an enumerated denoising model."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.receipt_heterogeneity_d05.evaluate import evaluate, forecast as service, odds, shared_delta
from scored_context_incumbent import ART

FAMILY = "discrete_receipt_diffusion_d05"


def forecast(tag, ids, y, t, q):
    with np.load(ART / FAMILY / f"{tag}.npz") as z:
        support = z["t"]
        assert np.isin(support, t).all()
        for key, val in (("q", q), ("ids", ids[q]), ("labels", y[support])):
            np.testing.assert_array_equal(z[key], val)
        np.testing.assert_array_equal(np.sort(z["permuted"]), np.sort(ids[support]))
        ll = z["ll"]
    with np.load(ART / "receipt_pair_density_d05" / f"{tag}_factors.npz") as z:
        np.testing.assert_array_equal(z["q"], q)
        reg = z["views"][0]
    direct = (ll[:, 1] - ll[:, 0]).clip(-3, 3)
    a, b = service(tag, ids, y, t, q)
    joint = shared_delta(direct, odds(b[0]) - odds(a))
    base = odds(reg) + ll[0, 0]
    return expit(base), expit(base + np.stack([direct, joint]))


if __name__ == "__main__":
    evaluate(
        FAMILY,
        forecast,
        ("discrete", "shared"),
        dict(
            discrete="rank_first_discrete_receipt_diffusion",
            shared="rank_first_shared_discrete_service_pattern",
        ),
    )
