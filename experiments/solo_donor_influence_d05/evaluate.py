"""Read weight- and target-influence forecasts without relying on their fitting environment."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.solo_domain_transport_d05.evaluate import run as evaluate
from kaggle_workflow import sha256
from scored_context_incumbent import ART

OUT = ART / "solo_donor_influence_d05"
REPORT = ROOT / "reports" / OUT.name


def read(tag, kind, ids, y, t, q, size):
    label = kind == "target"
    stem = f"{tag}_target" if label else tag
    protocol = "target_protocol.json" if label else "protocol.json"
    with np.load(OUT / f"{stem}.npz") as z:
        ix = q[size[q] == 1]
        for k, v in (("active", ix), ("t", t), ("q", q), ("ids", ids[ix]), ("labels", y[t])):
            np.testing.assert_array_equal(z[k], v)
        assert z["protocol"].item() == sha256(REPORT / protocol)
        if label:
            assert z["source"].item() == sha256(OUT / f"{tag}.npz")
            diagnostics = dict(
                moved_mass=z["mass"].tolist(), first_order_guide_loss=z["derivatives"].tolist()
            )
        else:
            src = z["source"]
            np.testing.assert_array_equal(
                np.sort(np.r_[z["guide_a"], z["guide_b"]]), np.flatnonzero(size[t] == 1)
            )
            np.testing.assert_array_equal(src, np.flatnonzero(size[t] > 1))
            np.testing.assert_allclose(
                z["finite_differences"][:, 0], z["finite_differences"][:, 1], rtol=0.012, atol=3e-6
            )
            diagnostics = dict(
                derivative_analytic_and_finite_difference=z["finite_differences"].tolist(),
                guide_correlation=float(np.corrcoef(z["influences"])[0, 1]),
            )
        p = z["scores"]
    a = p[0]
    changes = (odds(p[1:]) - odds(a)).reshape(2, 2, len(ix))
    head = expit(odds(a) + np.concatenate([shared_delta(*changes)[None], changes]))
    return ix, a, head, diagnostics


if __name__ == "__main__":
    for kind in sys.argv[1:]:
        label = kind == "target"
        variant = (
            "_target" if label else "",
            "target_protocol.json" if label else "protocol.json",
            "rank_first_solo_target_influence" if label else "rank_first_solo_donor_influence",
            ("both_guides", "guide_a", "guide_b"),
        )
        evaluate(kind, reader=read, out=OUT, report_dir=REPORT, variant=variant)
