"""Compare the same full transported-outcome likelihood in dollars and in primitive multipliers."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from experiments.budget_edge_density_d05.evaluate import evaluate, FEES
from experiments.discrete_basket_likelihood_d05.evaluate import OUT, REPORT
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from kaggle_workflow import sha256


def joint(logs):
    return logsumexp(logs[1] + logs[0, :, :, ::-1], axis=2) - np.log(2)


def read(tag, kind, data, ids, y, t, q):
    s = t[data[3][t]]
    ix = q[data[3][q]]
    original, changes, proper = [], [], []
    raw = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{part}.csv", usecols=["PassengerId", "HomePlanet", *FEES])
            for part in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(raw.PassengerId, ids)
    train = raw.iloc[s]
    face = (train[FEES].to_numpy() > 0) @ (1 << np.arange(5))
    total = data[0][s]
    strata = pd.DataFrame(
        dict(
            home=train.HomePlanet.fillna("__MISSING__").to_numpy(),
            face=face,
            quartile=np.searchsorted(np.quantile(total, [0.25, 0.5, 0.75]), total),
        )
    )
    perm = y[s].copy()
    rng = np.random.default_rng(6589)
    for cell in strata.groupby(list(strata), sort=True).indices.values():
        perm[cell] = rng.permutation(y[s][cell])
    with np.load(OUT / f"{tag}.npz") as z:
        prior = odds(z["head"][0])
    for suffix in ("", "_shuffled"):
        with (
            np.load(OUT / f"{tag}{suffix}.npz") as dollar,
            np.load(OUT / f"{tag}_multipliers{suffix}.npz") as mult,
            np.load(OUT / f"{tag}{suffix}_lattice.npz") as lattice,
        ):
            for z in (dollar, mult):
                for k, v in (
                    ("t", t),
                    ("q", q),
                    ("s", s),
                    ("ids", ids[ix]),
                    ("active", ix),
                    ("labels", y[s]),
                ):
                    np.testing.assert_array_equal(z[k], v)
                if suffix:
                    np.testing.assert_array_equal(z["used_labels"], perm)
            assert lattice["source"].item() == sha256(OUT / f"{tag}{suffix}_parameters.npz")
            np.testing.assert_array_equal(lattice["ids"], ids[ix])
            a = joint(dollar["ll"])
            old = a[1] - a[0]
            original.append(expit(prior + old))
            d = []
            for ll in (lattice["exact"], mult["ll"], lattice["nearest"]):
                l = joint(ll)
                d.append(l[1] - l[0] - old)
            changes.append([shared_delta(d[0], d[1]), *d])
            proper.append(joint(lattice["exact"]))
    orig = np.stack(original)
    moves = np.stack(changes, axis=1)
    return (
        ix,
        orig,
        expit(odds(orig) + moves),
        np.stack(proper),
        dict(target_fraction_exchanged=float(np.mean(perm != y[s]))),
    )


if __name__ == "__main__":
    evaluate(
        "joint_mass",
        read,
        OUT,
        REPORT,
        "joint_mass_protocol.json",
        ("shared", "strict_lattice", "multiplier", "nearest_lattice"),
        "rank_first_exact_joint_basket_mass",
        "_shuffled_lattice",
    )
