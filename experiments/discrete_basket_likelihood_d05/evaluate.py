"""Replay conditional and marginal integer probability masses for each transport outcome."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit, logsumexp
from scored_context_incumbent import ART
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.budget_edge_density_d05.evaluate import evaluate
from kaggle_workflow import sha256

OUT = ART / "discrete_basket_likelihood_d05"
REPORT = ROOT / "reports" / OUT.name


def read(tag, kind, data, ids, y, t, q):
    s = t[data[3][t]]
    ix = q[data[3][q]]
    scaled = kind == "multipliers"
    suffix = "_multipliers" if scaled else ""
    protocol = "multiplier_protocol.json" if scaled else "protocol.json"
    with np.load(OUT / f"{tag}{suffix}.npz") as z:
        for k, v in (("s", s), ("active", ix), ("ids", ids[ix]), ("t", t), ("q", q), ("labels", y[s])):
            np.testing.assert_array_equal(z[k], v)
        assert z["check"].item() < 1e-12 and z["protocol"].item() == sha256(REPORT / protocol)
        ll = z["ll"]
        independent = ll[0].sum(-1)
        # Each order combines one unconditional and one conditional positive-integer distribution.
        pairs = ll[1:] + ll[0, :, :, ::-1]
        corrections = pairs - independent[None, :, :, None]
        np.testing.assert_allclose(corrections, ll[1:] - ll[0], atol=1e-10)
        p, r = (corrections[:, 1] - corrections[:, 0]).transpose(2, 0, 1)
        p0, pa, pb, pab = z["head"]
        base = odds(pa) + odds(pb) - odds(p0)
        interaction = odds(pab) - base
        agree = shared_delta(p, r)
        delta = np.stack([shared_delta(agree, interaction), agree, p, r, np.tile(interaction, (2, 1))])
        proper = logsumexp(pairs, axis=3) - np.log(2)
        info = dict(mean_log_ratio_by_arm_outcome_direction=corrections.mean(2).tolist())
    return ix, np.tile(expit(base), (2, 1)), expit(base + delta), proper, info


if __name__ == "__main__":
    for kind in sys.argv[1:] or ["integer_baskets"]:
        scaled = kind == "multipliers"
        evaluate(
            kind,
            read,
            OUT,
            REPORT,
            "multiplier_protocol.json" if scaled else "protocol.json",
            ("shared", "two_orders", "personal_given_retail", "retail_given_personal", "discriminative"),
            "rank_first_basket_scale_multipliers" if scaled else "rank_first_discrete_basket_interaction",
            "_multipliers" if scaled else "",
        )
