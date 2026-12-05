"""Compare conditional and registration-blind charge energies using the same underlying evidence."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.receipt_heterogeneity_d05.evaluate import evaluate, forecast as service, odds, shared_delta
from experiments.receipt_pair_density_d05.interaction import forecast as tree
from scored_context_incumbent import ART

FAMILY = "receipt_diffusion_d05"


def forecast(tag, ids, y, t, q):
    with np.load(ART / FAMILY / f"{tag}.npz") as z:
        s = z["t"]
        for key, val in (("q", q), ("ids", ids[q]), ("labels", y[s])):
            np.testing.assert_array_equal(z[key], val)
        assert np.isin(s, t).all()
        np.testing.assert_array_equal(np.sort(z["permuted"]), np.sort(ids[s]))
        energy = z["density"]
        assert not np.any(energy[:, :, ~z["active"]])
    a, b, *_ = tree(tag, ids, y, t, q)
    old, _ = service(tag, ids, y, t, q)
    base = odds(old) + energy[0, 0].clip(-8, 8)
    delta = (energy[:, 1] - energy[:, 0]).clip(-3, 3)
    common = shared_delta(delta, odds(b) - odds(a))
    return expit(base), expit(base + np.stack([delta, common]))


if __name__ == "__main__":
    evaluate(
        FAMILY,
        forecast,
        ("denoising", "shared"),
        dict(
            denoising="rank_first_conditional_charge_diffusion", shared="rank_first_shared_charge_diffusion"
        ),
    )
