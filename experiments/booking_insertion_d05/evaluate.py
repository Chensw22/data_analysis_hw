"""Compare direct and generative evidence of the observed insertion position."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "booking_insertion_d05"
REPORT = ROOT / "reports" / OUT.name
METHODS = ("shared", "direct", "conditional")


def read(tag, ids, y, t, q, size):
    ix = q[size[q] > 1]
    with np.load(OUT / f"{tag}.npz") as z:
        for key, val in (("active", ix), ("q", q), ("t", t), ("ids", ids[ix]), ("labels", y[t])):
            np.testing.assert_array_equal(z[key], val)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        scores = z["p"]
    assert ((scores > 0) & (scores < 1)).all()
    base, obs, uncond, negative, positive = scores.transpose(1, 0, 2)
    discr = odds(obs) - odds(base)
    gen = np.log(positive) - np.log(negative)
    moves = np.stack([shared_delta(discr, gen), discr, gen])
    return ix, base, expit(odds(base) + moves), np.stack([negative, positive], axis=1), uncond


def main():
    ids, y, parent, known, late = load_booking_conformity()
    _, g, n = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    size = n[g]
    scope = known & (size[: len(y)] > 1)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    priors = np.full((2, len(y)), np.nan)
    held, native = (np.full((3, 2, len(y)), np.nan) for _ in range(2))
    likelihood, ordinary = (np.zeros((2, len(y))) for _ in range(2))
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        ix, old, heads, prob, un = read(f"fold{k}", ids, y, t, q, size)
        held[:, :, q] = parent[q]
        held[:, :, ix] = replay(parent[ix], old, heads, 0.25, 1e-7)
        native[:, :, ix] = heads
        priors[:, ix] = old
        likelihood[:, ix] = prob[:, y[ix].astype(int), np.arange(len(ix))]
        ordinary[:, ix] = un
        report["folds"][str(k)] = comparison(y[q], parent[q], held[0, 0, q])
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    for name, mask in (("overall", known), ("later", late), ("eligible", scope)):
        m = mask & scope
        report[name] = {
            method: {
                arm: dict(
                    transfer=comparison(y[mask], parent[: len(y)][mask], held[i, j, mask]),
                    native=comparison(y[m], priors[j, m], native[i, j, m]),
                )
                for j, arm in enumerate(("real", "shuffled"))
            }
            for i, method in enumerate(METHODS)
        }
    losses = -np.log(likelihood[:, scope]).mean(1)
    report["insertion_log_loss"] = dict(
        given_outcome=losses.tolist(),
        unknown_outcome=(-np.log(ordinary[:, scope]).mean(1)).tolist(),
        uniform=float(np.log(size[: len(y)][scope]).mean()),
    )
    gain, null = [v["transfer"]["net"] for v in report["overall"]["shared"].values()]
    report["full_fit"] = bool(
        gain > max(0, null)
        and report["later"]["shared"]["real"]["transfer"]["net"] >= 0
        and losses[0] < losses[1]
    )
    if report["full_fit"] and (OUT / "full.npz").is_file():
        q = np.arange(len(y), len(ids))
        ix, old, h, *_ = read("full", ids, y, np.arange(len(y)), q, size)
        a = parent[q].copy()
        b = a.copy()
        a[ix - len(y)], b[ix - len(y)] = old[0], h[0, 0]
        p = replay(parent[q], a, b, 0.25, 1e-7)
        report["changed"] = int(((p >= 0.5) != (parent[q] >= 0.5)).sum())
        freeze(
            ids[q], parent[q], a, b, p, report, version="rank_first_booking_insertion_likelihood", weight=0.25
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(gain, null, losses, report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
