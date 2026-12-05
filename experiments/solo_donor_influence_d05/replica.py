"""Recheck target adaptation using a redrawn singleton partition and their shared correction."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.solo_donor_influence_d05.evaluate import OUT, REPORT, read as first
from experiments.solo_domain_transport_d05.evaluate import run as evaluate
from kaggle_workflow import sha256


def read(tag, kind, ids, y, t, q, size):
    ix, base, original, _ = first(tag, "target", ids, y, t, q, size)
    with np.load(OUT / f"{tag}_replica.npz") as z, np.load(OUT / f"{tag}.npz") as w:
        for k, val in (("active", ix), ("t", t), ("q", q), ("ids", ids[ix]), ("labels", y[t])):
            np.testing.assert_array_equal(z[k], val)
        assert z["protocol"].item() == sha256(REPORT / "replica_protocol.json") and z[
            "source"
        ].item() == sha256(OUT / f"{tag}.npz")
        np.testing.assert_array_equal(
            np.sort(np.r_[z["guide_a"], z["guide_b"]]), np.sort(np.r_[w["guide_a"], w["guide_b"]])
        )
        np.testing.assert_array_equal(base, z["scores"][0])
        overlap = int(len(np.intersect1d(z["guide_a"], w["guide_a"])))
        assert 0 < overlap < len(z["guide_a"])
        shifts = (odds(z["scores"][1:]) - odds(base)).reshape(2, 2, len(base))
    orig = odds(original[0]) - odds(base)
    new = shared_delta(*shifts)
    heads = expit(odds(base) + np.stack([shared_delta(orig, new), new, orig]))
    return ix, base, heads, dict(guide_a_overlap=overlap)


if __name__ == "__main__":
    evaluate(
        "replica",
        reader=read,
        out=OUT,
        report_dir=REPORT,
        variant=(
            "_replica",
            "replica_protocol.json",
            "rank_first_replicated_solo_target_influence",
            ("joint", "replica", "original"),
        ),
        required_positive=("replica",),
    )
