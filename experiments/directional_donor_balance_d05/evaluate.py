"""Replay all booking-held forecasts and compare genuine and distance-matched vote weights."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.directional_donor_balance_d05.run import OUT, REPORT, inputs
from experiments.receipt_heterogeneity_d05.evaluate import odds
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256


def read(tag, ids, y, t, q):
    a, b, _, donor, _, _, old, _, source = inputs(tag, ids, y)
    np.testing.assert_array_equal(a, t)
    np.testing.assert_array_equal(b, q)
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("donor", ids[donor]),
            ("source", source),
            ("base", old),
        ):
            np.testing.assert_array_equal(z[k], v)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        p = z["p"]
        orig = z["base"]
        ess = z["ess"]
        err = z["imbalance"]
    assert p.shape == (2, 2, 2, len(q)) and np.all((p > 0) & (p < 1))
    assert ((ess >= 1 - 1e-8) & (ess <= 32 + 1e-8)).all()
    mean = odds(p).mean(0)
    return expit(odds(orig).mean(0)), expit(np.concatenate([mean.mean(0, keepdims=True), mean])), ess, err, p


def main(
    reader=read,
    output=OUT,
    report_dir=REPORT,
    methods=("combined", "unit", "displacement"),
    version="rank_first_directional_donor_balance",
):
    ids, y, parent, known, late = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        folds, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    base = np.full(len(y), np.nan)
    held = np.full((3, 2, len(y)), np.nan)
    native = held.copy()
    sizes = []
    errors = []
    report = dict(reference=59376537, protocol=sha256(report_dir / "protocol.json"), folds={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (folds != k)), np.flatnonzero(known & (folds == k))
        a, b, ess, err, _ = reader(f"fold{k}", ids, y, t, q)
        base[q] = a
        native[:, :, q] = b
        held[:, :, q] = replay(parent[q], a, b, 0.25, 1e-7)
        report["folds"][k] = comparison(y[q], parent[q], held[0, 0, q])
        if ess is not None:
            sizes.append(ess)
            errors.append(err)
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    _, g, n = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    single = n[g[: len(y)]] == 1
    for label, m in (
        ("overall", known),
        ("later", late),
        ("solo", known & single),
        ("party", known & ~single),
    ):
        report[label] = {
            method: {
                arm: dict(
                    transfer=comparison(y[m], parent[: len(y)][m], held[i, j, m]),
                    native=comparison(y[m], base[m], native[i, j, m]),
                )
                for j, arm in enumerate(("real", "shuffled"))
            }
            for i, method in enumerate(methods)
        }
    if sizes:
        report["median_effective_sample_size"] = np.median(np.concatenate(sizes, axis=1), axis=1).tolist()
        report["average_displacement_norm"] = np.concatenate(errors, axis=2).mean(2).tolist()
    gain, null = [v["transfer"]["net"] for v in report["overall"]["combined"].values()]
    native = report["overall"]["combined"]["real"]["native"]["net"]
    later = report["later"]["combined"]["real"]["transfer"]["net"]
    report["eligible"] = bool(gain > max(0, null) and native > 0 and later >= 0)
    if report["eligible"] and (output / "full.npz").exists():
        q = np.arange(len(y), len(ids))
        a, b, *_ = reader("full", ids, y, np.arange(len(y)), q)
        new = replay(parent[q], a, b[0, 0], 0.25, 1e-7)
        report["changed"] = int(((new >= 0.5) != (parent[q] >= 0.5)).sum())
        freeze(ids[q], parent[q], a, b[0, 0], new, report, version=version, weight=0.25)
    (report_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(gain, null, native, later, report["eligible"])


if __name__ == "__main__":
    main()
