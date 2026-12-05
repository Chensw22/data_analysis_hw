"""Replay the two balanced chart banks on unseen bookings."""

from itertools import combinations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.budget_edge_density_d05.evaluate import evaluate
from experiments.causilo_full_control_d03.run import comparison
from experiments.primitive_receipt_coordinates_d05.evaluate import OUT, REPORT
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from kaggle_workflow import sha256


def read(tag, kind, data, ids, y, t, q):
    s, ix = t[data[2][t]], q[data[2][q]]
    source = OUT / f"{tag}_tree.npz"
    cycle = {(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)}
    pairs = list(combinations(range(5), 2))
    with np.load(OUT / f"{tag}_sharing.npz") as z, np.load(source) as tree:
        for key, value in (("t", t), ("q", q), ("s", s), ("active", ix), ("ids", ids[ix]), ("labels", y[s])):
            np.testing.assert_array_equal(tree[key], value)
            np.testing.assert_array_equal(z[key], value)
        assert z["source"].item() == sha256(source)
        assert tree["protocol"].item() == sha256(REPORT / "protocol.json")
        assert z["protocol"].item() == sha256(REPORT / "sharing_protocol.json")
        raw = dict(zip(tree["names"].tolist(), tree["p"], strict=True))
        single, pooled = z["independent"], z["pooled"]
        assert single.shape == pooled.shape == (2, 2, 5, len(ix))
        for p in (single, pooled):
            assert ((p > 0) & (p < 1)).all()
        for j, in_cycle in enumerate((True, False)):
            keys = [f"pair_{a}{b}" for a, b in pairs if ((a, b) in cycle) == in_cycle]
            np.testing.assert_array_equal(single[j, 0], [raw[key] for key in keys])
        perm = z["permutations"]
        np.testing.assert_array_equal(np.sort(perm, axis=1), np.tile(np.arange(5), (10, 1)))
        assert (perm != np.arange(5)).all()
    before, after = (odds(p).mean(2) for p in (single, pooled))
    shifts = after - before
    consensus = before.mean(0)
    moves = np.concatenate([shared_delta(*shifts)[None], shifts])
    forecasts = expit(consensus + moves)
    log_probs = np.log(np.stack([1 - forecasts[0], forecasts[0]], axis=1))
    diag = (
        {}
        if tag == "full"
        else {
            f"bank_{j}_{arm}": comparison(y[ix], expit(before[j, a]), expit(after[j, a]))
            for j in range(2)
            for a, arm in enumerate(("real", "permuted"))
        }
    )
    return ix, expit(consensus), forecasts, log_probs, diag


if __name__ == "__main__":
    evaluate(
        "sharing",
        read,
        OUT,
        REPORT,
        "sharing_protocol.json",
        ("shared", "bank_a", "bank_b"),
        "rank_first_shared_primitive_receipt_charts",
        "_sharing",
        outcome_comparison=True,
        paid=True,
    )
