"""Evaluate a frozen adjustment with its own reference on either whole-booking partition."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART


def compare(ids, y, champion, known, late, reader, methods, alternative=False):
    n = len(y)
    parent = np.full(n, np.nan)
    base = np.full((len(methods), n), np.nan)
    native = np.full((len(methods), 2, n), np.nan)
    held = native.copy()
    folds = {}
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, :n], z["reserved"][:n]
    for k in range(5):
        if alternative:
            tag = f"alt{k}"
            root = ART / "independent_booking_partition_d05"
            with np.load(root / f"fold{k}.npz") as z:
                t, q = z["t"], z["q"]
            with np.load(root / f"fold{k}_readouts.npz") as z:
                np.testing.assert_array_equal(z["ids"], ids[q])
                prior = z["parent"]
        else:
            tag = f"fold{k}"
            t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
            prior = champion[q]
        before, after = reader(tag, ids, y, t, q)
        assert before.shape == (len(methods), len(q)) and after.shape == (len(methods), 2, len(q))
        parent[q] = prior
        base[:, q] = before
        native[:, :, q] = after
        held[:, :, q] = replay(prior, before[:, None], after, 0.25, 1e-7)
        folds[k] = comparison(y[q], prior, held[0, 0, q])
    mask = np.ones(n, bool) if alternative else known
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(mask, held.shape))
    scopes = {"overall": mask, "later": late}
    if alternative:
        scopes["previously_evaluated"] = known
    report = dict(folds=folds)
    for label, m in scopes.items():
        report[label] = {
            meth: {
                arm: dict(
                    native=comparison(y[m], base[i, m], native[i, j, m]),
                    transfer=comparison(y[m], parent[m], held[i, j, m]),
                )
                for j, arm in enumerate(("real", "sham"))
            }
            for i, meth in enumerate(methods)
        }
    return report
