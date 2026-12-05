"""Test whether an empirical unit-mean density-ratio constraint improves the scored interaction."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.receipt_pair_density_d05.interaction import forecast as original
from experiments.receipt_pair_density_d05.scored import load as scored
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART

FAMILY = "receipt_ratio_normalization_d05"
REPORT = ROOT / "reports" / FAMILY


def read(tag, ids, y, t, q):
    base, prev, inferred, joint, _ = original(tag, ids, y, t, q)
    with np.load(ART / FAMILY / f"{tag}.npz") as z:
        assert z["source"].item() == sha256(ART / "receipt_pair_density_d05" / f"{tag}.npz")
        np.testing.assert_array_equal(z["ids"], ids[q])
        np.testing.assert_array_equal(z["q"], q)
        assert np.isin(z["bank"], t).all()
        assert (y[z["bank"]] == np.arange(2)[None, :, None]).all()
        bank = z["mean"]
    factors = [bank[:, 0], bank[:, 1], bank.mean(axis=1)]
    direct = odds(joint) - odds(base)
    delta = odds(inferred) - odds(base)
    heads = []
    for m in factors:
        adjusted = delta + np.log(m[:, 0]) - np.log(m[:, 1])
        heads.append(expit(odds(base) + shared_delta(direct, adjusted)))
    return prev, np.stack(heads), np.quantile(bank, [0, 0.25, 0.5, 0.75, 1]).tolist()


def main():
    ids, y, parent, known, late = scored()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    scores, heads = (np.full((3, 2, len(y)), np.nan) for _ in range(2))
    native = np.full((2, len(y)), np.nan)
    report = dict(reference=59382812, protocol=sha256(REPORT / "protocol.json"), folds={}, normalizers={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        a, b, quantiles = read(f"fold{k}", ids, y, t, q)
        native[:, q], heads[:, :, q] = a, b
        scores[:, :, q] = replay(parent[q], a, b, 0.25, 1e-7)
        report["folds"][str(k)] = comparison(y[q], parent[q], scores[2, 0, q])
        report["normalizers"][str(k)] = quantiles
    np.testing.assert_array_equal(np.isfinite(scores), np.broadcast_to(known, scores.shape))
    for phase, m in (("overall", known), ("later", late)):
        report[phase] = {
            view: {
                arm: dict(
                    native=comparison(y[m], native[j, m], heads[i, j, m]),
                    transfer=comparison(y[m], parent[: len(y)][m], scores[i, j, m]),
                )
                for j, arm in enumerate(("real", "permuted"))
            }
            for i, view in enumerate(("first", "second", "pooled"))
        }
    nets = {k: [p["transfer"]["net"] for p in arm.values()] for k, arm in report["overall"].items()}
    n, null = nets["pooled"]
    report["full_fit"] = (
        n > max(0, null)
        and min(nets["first"][0], nets["second"][0], report["later"]["pooled"]["real"]["transfer"]["net"])
        >= 0
    )
    if report["full_fit"] and (ART / FAMILY / "full.npz").exists():
        q = np.arange(len(y), len(ids))
        a, b, _ = read("full", ids, y, np.arange(len(y)), q)
        pred = replay(parent[q], a[0], b[2, 0], 0.25, 1e-7)
        report["test_changes"] = int(((pred >= 0.5) != (parent[q] >= 0.5)).sum())
        freeze(
            ids[q],
            parent[q],
            a[0],
            b[2, 0],
            pred,
            report,
            version="rank_first_normalized_receipt_ratio",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(nets, report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
