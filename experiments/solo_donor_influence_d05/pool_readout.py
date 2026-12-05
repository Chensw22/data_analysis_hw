"""Replay the pooled soft-target probabilities in the scoring environment."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.solo_donor_influence_d05.evaluate import OUT, REPORT
from experiments.solo_domain_transport_d05.evaluate import run as evaluate
from kaggle_workflow import sha256


def read(tag, kind, ids, y, t, q, size):
    ix = q[size[q] == 1]
    with np.load(OUT / f"{tag}_pooled.npz") as z, np.load(OUT / f"{tag}_target.npz") as ref:
        for k, v in (
            ("ids", ids[ix]),
            ("active", ix),
            ("t", t),
            ("q", q),
            ("labels", y[t]),
            ("baseline", ref["scores"][0]),
        ):
            np.testing.assert_array_equal(z[k], v)
        np.testing.assert_allclose(z["target_delta"][0], z["target_delta"][1:].mean(0), rtol=0, atol=1e-12)
        assert z["source"].item() == sha256(OUT / f"{tag}_target.npz") and z["protocol"].item() == sha256(
            REPORT / "pooled_protocol.json"
        )
        a, b = z["baseline"], z["scores"]
        d = z["target_delta"]
        return ix, a, b, dict(average_absolute_target_change=np.mean(abs(d), axis=2).tolist())


if __name__ == "__main__":
    evaluate(
        "pooled",
        reader=read,
        out=OUT,
        report_dir=REPORT,
        variant=(
            "_pooled",
            "pooled_protocol.json",
            "rank_first_pooled_solo_target_influence",
            ("pooled", "bank_a", "bank_b"),
        ),
        required_nonnegative=("bank_a", "bank_b"),
    )
