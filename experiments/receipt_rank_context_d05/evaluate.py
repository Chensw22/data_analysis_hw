"""Read direct and Bayes-conditioned price rank models on each booking-held panel."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit
from experiments.budget_edge_density_d05.evaluate import evaluate, FEES
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.receipt_rank_context_d05.ranks import ranked
from scored_context_incumbent import ART
from kaggle_workflow import sha256

OUT = ART / "receipt_rank_context_d05"
REPORT = ROOT / "reports" / OUT.name


def read(tag, kind, data, ids, y, t, q):
    alloc = kind == "allocation"
    v = data[1] if alloc else data[0]
    mask = data[3] if alloc else data[2]
    eligible = t[mask[t]]
    ix = q[mask[q]]
    raw = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{kind}.csv", usecols=["PassengerId", "HomePlanet", *FEES])
            for kind in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(raw.PassengerId, ids)
    home = raw.HomePlanet.fillna("__MISSING__").to_numpy()
    used = raw[FEES].to_numpy() > 0
    s = np.sort(np.random.default_rng(334).choice(eligible, size=2048, replace=False))
    rank, bin_ = ranked(v, eligible, np.r_[s, ix], ids, home, used @ (1 << np.arange(5)), used.sum(1))
    with np.load(OUT / f"{tag}_{kind}.npz") as z:
        for k, val in (
            ("t", t),
            ("q", q),
            ("eligible", eligible),
            ("s", s),
            ("support", ids[s]),
            ("labels", y[s]),
            ("ids", ids[ix]),
            ("active", ix),
            ("ranks", rank),
            ("bins", bin_),
        ):
            np.testing.assert_array_equal(z[k], val)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        np.testing.assert_array_equal(z["training"][0], bin_[: len(s)])
        for c in (0, 1):
            np.testing.assert_array_equal(
                np.sort(z["training"][0, y[s] == c]), np.sort(z["training"][1, y[s] == c])
            )
        raw = z["joint"].reshape(2, len(ix), 2, 4)
        np.testing.assert_allclose(raw.sum((2, 3)), 1, atol=1e-6)
        picked = np.take_along_axis(raw, bin_[len(s) :][None, :, None, None], axis=3)[..., 0]
        marg = raw.sum(3)
        local = np.log(picked / marg).transpose(0, 2, 1)
        delta = local[:, 1] - local[:, 0]
        cond = picked[:, :, 1] / picked.sum(2)
        np.testing.assert_allclose(
            odds(cond) - odds(marg[:, :, 1] / marg.sum(2)), delta, rtol=1e-7, atol=1e-7
        )
        base = np.tile(z["base"], (2, 1))
        direct = odds(z["direct"]) - odds(base)
        diag = dict(
            changed_fraction=float((z["training"][0] != z["training"][1]).mean()),
            held_rank_counts=np.bincount(bin_[len(s) :], minlength=4).tolist(),
        )
    move = np.stack([shared_delta(direct, delta), direct, delta])
    return ix, base, expit(odds(base) + move), local, diag


if __name__ == "__main__":
    for kind in sys.argv[1:]:
        evaluate(
            kind,
            read,
            OUT,
            REPORT,
            "protocol.json",
            ("shared", "direct", "conditional"),
            f"rank_first_{kind}_conditional_rank_context",
            f"_{kind}",
        )
