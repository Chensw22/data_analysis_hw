"""Evaluate receipt interactions on all held bookings and on observed and incomplete zero bills."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_pair_density_d05.interaction import forecast as scored_interaction
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

FAMILY = "receipt_heterogeneity_d05"


def odds(p):
    return logit(np.clip(p, 1e-7, 1 - 1e-7))


def shared_delta(a, b):
    return np.where(a * b > 0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)


def groups_for_report(ids):
    cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
    frame = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{part}.csv", usecols=["PassengerId", *cols])
            for part in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(frame.PassengerId, ids)
    positive = frame[cols].gt(0).any(axis=1).to_numpy()
    complete = frame[cols].notna().all(axis=1).to_numpy()
    return dict(
        any_positive=positive,
        complete_zero=~positive & complete,
        partial_without_positive=~positive & ~complete,
    )


def forecast(tag, ids, y, t, q):
    with np.load(ART / FAMILY / f"{tag}.npz") as z:
        for key, val in (("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t])):
            np.testing.assert_array_equal(z[key], val)
        root, real, placebo = z["ll"]
    with np.load(ART / "receipt_pair_density_d05" / f"{tag}_factors.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids[q])
        reg = z["views"][0]
    a, b, *_ = scored_interaction(tag, ids, y, t, q)
    prior = odds(reg) + root
    delta = np.stack([real, placebo]) - root
    joint = shared_delta(delta, odds(b) - odds(a))
    return expit(prior), expit(prior + np.stack([delta, joint]))


def evaluate(
    family,
    reader,
    methods,
    releases,
    *,
    protocol="protocol.json",
    output="results.json",
    full_file="full.npz",
    full_dependencies=(),
):
    ids, y, parent, known, later = load_booking_conformity()
    subgroups = groups_for_report(ids)
    report_dir = ROOT / "reports" / family
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        folds, res = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    base = np.full(len(y), np.nan)
    native, held = (np.full((len(methods), 2, len(y)), np.nan) for _ in range(2))
    report = dict(reference=59376537, protocol=sha256(report_dir / protocol), folds={})
    for k in range(5):
        t, q = np.flatnonzero(~res & (folds != k)), np.flatnonzero(known & (folds == k))
        old, new = reader(f"fold{k}", ids, y, t, q)
        base[q], native[:, :, q] = old, new
        held[:, :, q] = replay(parent[q], old, new, 0.25, 1e-7)
        report["folds"][str(k)] = {
            name: comparison(y[q], parent[q], held[i, 0, q]) for i, name in enumerate(methods)
        }
    assert np.array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    for name, mask in {
        "overall": known,
        "later": later,
        **{k: v[: len(y)] & known for k, v in subgroups.items()},
    }.items():
        report[name] = {
            method: {
                arm: dict(
                    native=comparison(y[mask], base[mask], native[i, j, mask]),
                    transfer=comparison(y[mask], parent[: len(y)][mask], held[i, j, mask]),
                )
                for j, arm in enumerate(("true", "permuted"))
            }
            for i, method in enumerate(methods)
        }
    eligible = [
        m
        for m in releases
        if report["overall"][m]["true"]["transfer"]["net"]
        > max(0, report["overall"][m]["permuted"]["transfer"]["net"])
        and report["later"][m]["true"]["transfer"]["net"] >= 0
    ]
    report["selected"] = eligible[0] if eligible else None
    if eligible and all(p.is_file() for p in (ART / family / full_file, *full_dependencies)):
        q = np.arange(len(y), len(ids))
        old, new = reader("full", ids, y, np.arange(len(y)), q)
        method = eligible[0]
        result = new[methods.index(method), 0]
        pred = replay(parent[q], old, result, 0.25, 1e-7)
        report["test_changes"] = int(((pred >= 0.5) != (parent[q] >= 0.5)).sum())
        freeze(ids[q], parent[q], old, result, pred, report, version=releases[method], weight=0.25)
    (report_dir / output).write_text(json.dumps(report, indent=2) + "\n")
    print(
        {m: [v["transfer"]["net"] for v in report["overall"][m].values()] for m in methods},
        report["selected"],
        flush=True,
    )


if __name__ == "__main__":
    evaluate(
        FAMILY,
        forecast,
        ("tree", "shared"),
        dict(tree="rank_first_service_association_tree", shared="rank_first_shared_service_association"),
    )
