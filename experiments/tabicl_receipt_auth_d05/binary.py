"""Isolate the change in outcome classification due to learning the four joint labels."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.receipt_heterogeneity_d05.evaluate import evaluate, odds, shared_delta
from experiments.tabicl_receipt_auth_d05.evaluate import FAMILY
from scored_context_incumbent import ART


def forecast(tag, ids, y, t, q):
    with np.load(ART / FAMILY / f"{tag}.npz") as z, np.load(ART / FAMILY / f"{tag}_binary.npz") as control:
        s = z["s"]
        for key, val in (("s", s), ("q", q), ("ids", ids[q]), ("labels", y[s]), ("donors", z["donors"])):
            np.testing.assert_array_equal(z[key], val)
            np.testing.assert_array_equal(control[key], val)
        assert np.isin(s, t).all()
        raw = z["prob"].reshape(2, len(q), 2, 2)
        original, augmented = control["prob"]
    p = raw[:, :, 1, 1] / raw[:, :, :, 1].sum(2)
    delta = odds(p) - odds(augmented)
    shared = shared_delta(delta, odds(p) - odds(original))
    return augmented, np.stack([p, expit(odds(augmented) + shared)])


if __name__ == "__main__":
    evaluate(
        FAMILY,
        forecast,
        ("augmented", "both"),
        dict(
            augmented="rank_first_tabicl_authentic_binary",
            both="rank_first_tabicl_authentic_binary_agreement",
        ),
        protocol="binary_protocol.json",
        output="binary.json",
        full_file="full_binary.npz",
    )
