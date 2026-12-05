"""Compare conditional and marginalized predictions for cross-booking assignment likelihoods."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.matched_set_likelihood_d05.run import OUT, REPORT, scores
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256


def read(tag, ids, y, t, q):
    _, source = scores(tag, ids, t, q)
    g = ids.astype("U4")
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t]), ("source", source)):
            np.testing.assert_array_equal(z[k], v)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        a, b = z["bank0"], z["bank1"]
        assert not np.intersect1d(g[a], g[b]).size
        np.testing.assert_array_equal(np.sort(np.r_[a, b]), t)
        for i, own, other in ((0, a, b), (1, b, a)):
            train = z[f"train{i}"]
            ask = z[f"ask{i}"]
            donors = ask[:, :, 1:]
            np.testing.assert_array_equal(train[:, 0], own)
            assert np.isin(train, own).all()
            np.testing.assert_array_equal(ask[:, :, 0], np.tile(q[:, None], (1, ask.shape[1])))
            assert np.isin(donors, other).all() and not np.intersect1d(g[t], g[q]).size
            for group in (g[train], g[donors.reshape(len(q), -1)]):
                arranged = np.sort(group, axis=1)
                assert (arranged[:, 1:] != arranged[:, :-1]).all()
            np.testing.assert_array_equal(z[f"donor_labels{i}"], y[donors])
        p = z["p"]
        quality = z["quality"]
    assert p.shape == (2, 3, 2, len(q), 3) and ((p > 0) & (p < 1)).all()
    avg = odds(p).mean(-1)
    change = avg[:, 1:] - avg[:, :1]
    known, integrated = change.mean(0).swapaxes(0, 1)
    base = avg[:, 0].mean((0, 1))
    banks = shared_delta(change[:, :, 0], change[:, :, 1])
    pred = expit(base + np.stack([shared_delta(known, integrated), known, integrated, *banks]))
    logmass = np.zeros((3, len(q)))
    if tag != "full":
        observed = np.take_along_axis(quality, y[q][None, None, :, None, None].astype(int), axis=-1)[..., 0]
        logmass = observed.mean((0, 3))
    return expit(base), pred, logmass, expit(avg)


def main():
    ids, y, parent, known, later = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    base = np.full(len(y), np.nan)
    proper = np.full((3, len(y)), np.nan)
    held = np.full((5, 2, len(y)), np.nan)
    native = held.copy()
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        a, b, quality, _ = read(f"fold{k}", ids, y, t, q)
        base[q], native[:, :, q], proper[:, q] = a, b, quality
        held[:, :, q] = replay(parent[q], a, b, 0.25, 1e-7)
        report["folds"][k] = comparison(y[q], parent[q], held[0, 0, q])
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    _, group, size = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    solo = size[group[: len(y)]] == 1
    for name, m in (("overall", known), ("later", later), ("solo", known & solo), ("party", known & ~solo)):
        report[name] = {
            method: {
                arm: dict(
                    transfer=comparison(y[m], parent[: len(y)][m], held[i, j, m]),
                    native=comparison(y[m], base[m], native[i, j, m]),
                )
                for j, arm in enumerate(("real", "shuffled"))
            }
            for i, method in enumerate(("shared", "conditioned", "marginal", "bank_a", "bank_b"))
        }
    loss = -proper[:, known].mean(1)
    report["conditional_subset_log_loss"] = dict(zip(("additive", "pair", "sham"), loss, strict=True))
    a, b = [v["transfer"]["net"] for v in report["overall"]["shared"].values()]
    late = report["later"]["shared"]["real"]["transfer"]["net"]
    report["full_fit"] = bool(a > max(0, b) and late >= 0 and loss[1] < loss[0])
    if report["full_fit"] and (OUT / "full.npz").is_file():
        q = np.arange(len(y), len(ids))
        baseline, heads, *_ = read("full", ids, y, np.arange(len(y)), q)
        pred = replay(parent[q], baseline, heads[0, 0], 0.25, 1e-7)
        report["changed"] = int(((pred >= 0.5) != (parent[q] >= 0.5)).sum())
        freeze(
            ids[q],
            parent[q],
            baseline,
            heads[0, 0],
            pred,
            report,
            version="rank_first_matched_set_likelihood",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(a, b, late, loss, report["full_fit"])


if __name__ == "__main__":
    main()
