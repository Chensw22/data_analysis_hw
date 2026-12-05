"""Evaluate separate changes to training inputs and query inputs against the incumbent."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.special import expit
from experiments.booking_surname_origin_d05.graph import graph, OUT, REPORT
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

EFFECTS = ("total", "query_only", "support_only", "interaction")


def read(tag, ids, y, t, q, data):
    roster, _, _, _, _, obs, home, sham = data
    np.testing.assert_array_equal(roster, ids)
    active = (obs[q] < 0) & (home[q] >= 0)
    before, corrections, raw = [], [], []
    for family in ("tree", "context"):
        with np.load(OUT / f"{tag}_refit_{family}.npz") as z:
            s = z["s"]
            if family == "tree":
                np.testing.assert_array_equal(s, t)
            else:
                with np.load(ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz") as ref:
                    np.testing.assert_array_equal(s, ref["anchor"])
            for k, val in (
                ("t", t),
                ("q", q),
                ("support", ids[s]),
                ("ids", ids[q]),
                ("labels", y[s]),
                ("active", active),
                ("home", home[q]),
                ("sham", sham[q]),
            ):
                np.testing.assert_array_equal(z[k], val)
            assert z["protocol"].item() == sha256(REPORT / "refit_protocol.json")
            p = z["p"]
        assert p.shape == (3, 3, len(q)) and ((p > 0) & (p < 1)).all()
        np.testing.assert_array_equal(p[:, 0, ~active], p[:, 1, ~active])
        np.testing.assert_array_equal(p[:, 0, ~active], p[:, 2, ~active])
        np.testing.assert_allclose(p[:, 1, home[q] == sham[q]], p[:, 2, home[q] == sham[q]], atol=1e-5)
        if family == "context":
            with np.load(ART / "tabicl_four_view_d03" / f"{tag}_ordinary.npz") as reference:
                np.testing.assert_array_equal(reference["query"], q)
                np.testing.assert_allclose(p[0, 0], reference["p"], rtol=0, atol=1e-5)
        a = odds(p)
        base = a[0, 0]
        total = np.stack([a[1, 1], a[2, 2]]) - base
        query, support = a[0, 1:] - base, a[1:, 0] - base
        before.append(base)
        corrections.append(np.stack([total, query, support, total - query - support]))
        raw.append(p)
    base = np.mean(before, axis=0)
    return expit(base), expit(base + shared_delta(*corrections)), np.stack(raw)


def main():
    ids, y, parent, known, later = load_booking_conformity()
    data = graph()
    obs, home = data[5:7]
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    base = np.full(len(y), np.nan)
    held = np.full((len(EFFECTS), 2, len(y)), np.nan)
    native = held.copy()
    report = dict(reference=59376537, protocol=sha256(REPORT / "refit_protocol.json"), folds={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        a, b, _ = read(f"fold{k}", ids, y, t, q, data)
        base[q], native[:, :, q] = a, b
        held[:, :, q] = replay(parent[q], a, b, 0.25, 1e-7)
        report["folds"][str(k)] = comparison(y[q], parent[q], held[0, 0, q])
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    repaired = known & (obs[: len(y)] < 0) & (home[: len(y)] >= 0)
    for name, m in (
        ("overall", known),
        ("later", later),
        ("repaired", repaired),
        ("unchanged_input", known & ~repaired),
    ):
        report[name] = {
            effect: {
                arm: dict(
                    native=comparison(y[m], base[m], native[i, j, m]),
                    transfer=comparison(y[m], parent[: len(y)][m], held[i, j, m]),
                )
                for j, arm in enumerate(("real", "shuffled"))
            }
            for i, effect in enumerate(EFFECTS)
        }
    real, null = [arm["transfer"]["net"] for arm in report["overall"]["total"].values()]
    quality = report["overall"]["total"]["real"]["native"]
    late = report["later"]["total"]["real"]["transfer"]["net"]
    report["full_fit"] = bool(
        real > max(0, null)
        and late >= 0
        and (quality["net"] > 0 or quality["after_log_loss"] < quality["before_log_loss"])
    )
    if report["full_fit"] and all(
        (OUT / f"full_refit_{family}.npz").is_file() for family in ("tree", "context")
    ):
        q = np.arange(len(y), len(ids))
        a, b, _ = read("full", ids, y, np.arange(len(y)), q, data)
        prediction = replay(parent[q], a, b[0, 0], 0.25, 1e-7)
        report["changed"] = int(((parent[q] >= 0.5) != (prediction >= 0.5)).sum())
        freeze(
            ids[q],
            parent[q],
            a,
            b[0, 0],
            prediction,
            report,
            version="rank_first_native_origin_refit",
            weight=0.25,
        )
    (REPORT / "refit_results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(real, null, late, quality["net"], report["full_fit"])


if __name__ == "__main__":
    main()
