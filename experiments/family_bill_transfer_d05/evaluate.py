"""Verify that both source-family banks and all solo training targets are distinct."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.budget_edge_density_d05.evaluate import roster
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256

OUT = ART / "family_bill_transfer_d05"
REPORT = ROOT / "reports" / OUT.name


def read(tag, ids, y, t, q, elig):
    ix = q[elig[q]]
    s = t[elig[t]]
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (("t", t), ("q", q), ("s", s), ("active", ix), ("ids", ids[ix]), ("labels", y[s])):
            np.testing.assert_array_equal(z[k], v)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        g = ids.astype("U4")
        a, b = z["bank0"], z["bank1"]
        assert not np.intersect1d(g[a], g[b]).size and np.isin(np.r_[a, b], t).all()
        assert not np.intersect1d(g[np.r_[a, b]], g[np.r_[s, ix]]).size
        for i, source in enumerate((b, a)):
            donors = z[f"donors{i}"]
            assert np.isin(donors, source).all() and donors.shape == (len(s) + len(ix), 2, 3)
            np.testing.assert_array_equal(z[f"anchor_labels{i}"], y[donors])
            ordered = np.sort(g[donors].reshape(len(donors), 6), axis=1)
            assert (ordered[:, 1:] != ordered[:, :-1]).all()
        base = z["base"]
        raw = z["models"]
    move = odds(raw) - odds(base)
    return ix, base, expit(odds(base) + np.concatenate([shared_delta(*move)[None], move]))


def main():
    ids, y, parent, known, later = load_booking_conformity()
    _, g, size = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    elig = (size[g] == 1) & roster(ids)[2]
    active = known & elig[: len(y)]
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    old = np.full(len(y), np.nan)
    native, held = (np.full((3, 2, len(y)), np.nan) for _ in range(2))
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        ix, a, b = read(f"fold{k}", ids, y, t, q, elig)
        old[ix] = a
        native[:, :, ix] = b
        held[:, :, q] = parent[q]
        held[:, :, ix] = replay(parent[ix], a, b, 0.25, 1e-7)
        report["folds"][str(k)] = comparison(y[q], parent[q], held[0, 0, q])
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    for name, m in (("overall", known), ("later", later), ("eligible", active)):
        v = m & active
        report[name] = {
            method: {
                arm: dict(
                    transfer=comparison(y[m], parent[: len(y)][m], held[i, j, m]),
                    native=comparison(y[v], old[v], native[i, j, v]),
                )
                for j, arm in enumerate(("real", "shuffled"))
            }
            for i, method in enumerate(("shared", "map_a", "map_b"))
        }
    a, b = [v["transfer"]["net"] for v in report["overall"]["shared"].values()]
    quality = report["eligible"]["shared"]["real"]["native"]
    report["full_fit"] = bool(
        a > max(0, b)
        and report["later"]["shared"]["real"]["transfer"]["net"] >= 0
        and (quality["net"] > 0 or quality["after_log_loss"] < quality["before_log_loss"])
    )
    if report["full_fit"] and (OUT / "full.npz").is_file():
        q = np.arange(len(y), len(ids))
        ix, ref, delta = read("full", ids, y, np.arange(len(y)), q, elig)
        p = parent[q]
        old = p.copy()
        new = p.copy()
        old[ix - len(y)], new[ix - len(y)] = ref, delta[0, 0]
        pred = replay(p, old, new, 0.25, 1e-7)
        report["changed"] = int(((pred >= 0.5) != (p >= 0.5)).sum())
        freeze(ids[q], p, old, new, pred, report, version="rank_first_family_receipt_transfer", weight=0.25)
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(a, b, report["later"]["shared"]["real"]["transfer"]["net"], quality["net"], report["full_fit"])


if __name__ == "__main__":
    main()
