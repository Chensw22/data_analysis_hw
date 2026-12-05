"""Cross-check each TabICL authenticity contrast against independent tree estimates."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.receipt_heterogeneity_d05.evaluate import evaluate, odds, shared_delta
from experiments.receipt_pair_density_d05.interaction import forecast as trees, interaction
from scored_context_incumbent import ART

FAMILY = "tabicl_receipt_auth_d05"


def forecast(tag, ids, y, t, q):
    with np.load(ART / FAMILY / f"{tag}.npz") as z:
        s = z["s"]
        for key, v in (("q", q), ("ids", ids[q]), ("labels", y[s])):
            np.testing.assert_array_equal(z[key], v)
        assert np.isin(s, t).all() and len(np.unique(s)) == 1024
        np.testing.assert_array_equal(np.sort(z["donors"]), np.sort(ids[s]))
        assert all(a[:4] != b[:4] for a, b in zip(z["donors"], ids[s]))
        raw = z["prob"].reshape(2, len(q), 2, 2)
    with np.load(ART / "receipt_pair_density_d05" / f"{tag}_factors.npz") as z:
        np.testing.assert_array_equal(z["q"], q)
        old, new, *_ = interaction(raw, z["sleep"], *z["views"])
    prev, b, *_ = trees(tag, ids, y, t, q)
    np.testing.assert_array_equal(old, prev)
    shared = expit(odds(old) + shared_delta(odds(new) - odds(old), odds(b) - odds(old)))
    return old, np.stack([new, shared])


if __name__ == "__main__":
    evaluate(FAMILY, forecast, ("tabicl", "shared"), dict(shared="rank_first_tabicl_receipt_authenticity"))
