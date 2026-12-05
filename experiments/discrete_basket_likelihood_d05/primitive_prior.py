"""Use consistent class priors when the primitive-denominator observation is made explicit."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.discrete_basket_likelihood_d05.joint_mass import joint
from experiments.discrete_basket_likelihood_d05.evaluate import OUT, REPORT
from experiments.budget_edge_density_d05.evaluate import evaluate
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from kaggle_workflow import sha256


def read(tag, kind, data, ids, y, t, q):
    ix = q[data[3][q]]
    s = t[data[3][t]]
    before = []
    moves = []
    info = []
    for suffix in ("", "_shuffled"):
        with (
            np.load(OUT / f"{tag}{suffix}.npz") as a,
            np.load(OUT / f"{tag}_multipliers{suffix}.npz") as b,
            np.load(OUT / f"{tag}{suffix}_lattice.npz") as l,
        ):
            for z in (a, b):
                for k, v in (("ids", ids[ix]), ("s", s), ("q", q), ("t", t), ("labels", y[s])):
                    np.testing.assert_array_equal(z[k], v)
            assert l["source"].item() == sha256(OUT / f"{tag}{suffix}_parameters.npz")
            if suffix:
                np.testing.assert_array_equal(a["used_labels"], b["used_labels"])
            raw = joint(a["ll"])
            base = odds(a["head"][0]) + raw[1] - raw[0]
            revised = []
            for ll in (l["exact"], b["ll"]):
                law = joint(ll)
                revised.append(odds(b["head"][0]) + law[1] - law[0] - base)
            direct = odds(b["head"][3]) - odds(a["head"][3])
            gen = shared_delta(*revised)
            moves.append(np.stack([shared_delta(gen, direct), gen, direct, *revised]))
            before.append(expit(base))
            info.append(float(np.mean(abs(odds(b["head"][0]) - odds(a["head"][0])))))
    old = np.stack(before)
    heads = expit(odds(old) + np.stack(moves, axis=1))
    proper = np.log(np.stack([1 - heads[0], heads[0]], axis=1).clip(1e-15, 1.0))
    return ix, old, heads, proper, dict(mean_absolute_prior_change=info)


if __name__ == "__main__":
    evaluate(
        "primitive_prior",
        read,
        OUT,
        REPORT,
        "primitive_prior_protocol.json",
        ("shared", "generative", "discriminative", "strict_support", "multiplier"),
        "rank_first_primitive_support_prior",
        "_shuffled_lattice",
        outcome_comparison=True,
    )
