"""Evaluate cross-fitted slope correction on the same rows and readouts as donor balancing."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.directional_donor_balance_d05.evaluate import main
from experiments.local_class_boundary_d05.logistic import OUT, REPORT, inputs, odds
from kaggle_workflow import sha256


def read(tag, ids, y, t, q):
    a, b, _, donor, cal, fit, old, _, source = inputs(tag, ids, y)
    np.testing.assert_array_equal(a, t)
    np.testing.assert_array_equal(b, q)
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("donor", ids[donor]),
            ("cal", ids[cal]),
            ("fit", ids[fit]),
            ("source", source),
            ("base", old),
        ):
            np.testing.assert_array_equal(z[k], v)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        p = z["p"]
    assert p.shape == (2, 2, 2, len(q)) and ((p > 0) & (p < 1)).all()
    mean = odds(p).mean(0)
    return (
        expit(odds(np.stack(old)).mean(0)),
        expit(np.concatenate([mean.mean(0, keepdims=True), mean])),
        None,
        None,
        p,
    )


if __name__ == "__main__":
    main(
        read,
        OUT,
        REPORT,
        ("combined", "odd_donors_fit", "even_donors_fit"),
        "rank_first_crossfit_local_logistic",
    )
