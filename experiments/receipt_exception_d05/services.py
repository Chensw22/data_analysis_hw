"""Jointly train the five service-specific exception encodings and decode their forecasts."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.catboost_single_missing_d03.run import SETTINGS, CATEGORIES, FEES
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lightpfn_d02.run import load_manifest
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "receipt_exception_d05"
REPORT = ROOT / "reports" / OUT.name


def stack(x):
    for c in CATEGORIES:
        x[c] = x[c].fillna("__MISSING__").astype(str)
    amounts = x[FEES].to_numpy(float)
    positive = amounts > 0
    total = np.nansum(amounts, axis=1)
    tables = []
    for j, fee in enumerate(FEES):
        value = amounts[:, j]
        table = x.assign(
            FocalService=fee,
            FocalAmount=value,
            FocalShare=value / np.maximum(1.0, total),
            OtherPositive=positive.sum(axis=1) - positive[:, j].astype(int),
        )
        tables.append(table)
    return pd.concat(tables, ignore_index=True), ~positive.T


def fold(tag, table, gates, t, q, ids, y):
    count = len(ids)
    idx = np.arange(len(gates))[:, None] * count
    tr = (idx + t).ravel()
    query = (idx + q).ravel()
    path = OUT / f"{tag}_services.npz"
    if not path.exists():
        heads = {}
        for mode, mask in (
            ("direct", np.zeros_like(gates)),
            ("matched", gates),
            ("cycled", np.roll(gates, -1, axis=0)),
        ):
            target = np.logical_xor(y[t], mask[:, t]).astype(int).ravel()
            model = CatBoostClassifier(**SETTINGS)
            model.fit(
                table.iloc[tr],
                target,
                sample_weight=np.full(len(tr), 1 / len(gates)),
                cat_features=[c for c in table if c in CATEGORIES or c == "FocalService"],
            )
            raw = model.predict_proba(table.iloc[query])[:, 1].reshape(len(gates), len(q))
            p = np.where(mask[:, q], 1 - raw, raw)
            heads[mode] = expit(logit(np.clip(p, 1e-7, 1 - 1e-7)).mean(axis=0))
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, q=q, ids=ids[q], train=ids[t], labels=y[t], **heads)
        tmp.replace(path)
    with np.load(path) as z:
        for key, v in (("q", q), ("ids", ids[q]), ("train", ids[t]), ("labels", y[t])):
            np.testing.assert_array_equal(z[key], v)
        return {key: z[key] for key in ("direct", "matched", "cycled")}


def run():
    x, y, g, ids = load_manifest()
    aligned, truth, best, known, later = load_booking_conformity()
    np.testing.assert_array_equal(truth, y)
    np.testing.assert_array_equal(ids, aligned)
    table, gates = stack(x)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    banks = {key: np.full(len(y), np.nan) for key in ("direct", "matched", "cycled")}
    folds = {}
    for k in (4, 0, 1, 2, 3):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        assert not np.intersect1d(g[t], g[q]).size
        p = fold(f"fold{k}", table, gates, t, q, ids, y)
        for key, val in p.items():
            banks[key][q] = val
        folds[str(k)] = comparison(y[q], best[q], replay(best[q], p["direct"], p["matched"], 0.25, 1e-7))
        print(k, folds[str(k)]["net"], flush=True)
    for val in banks.values():
        np.testing.assert_array_equal(np.isfinite(val), known)
    metrics = {}
    for key in ("matched", "cycled"):
        before, after = banks["direct"][known], banks[key][known]
        final = replay(best[: len(y)][known], before, after, 0.25, 1e-7)
        metrics[key] = dict(
            native=comparison(y[known], before, after),
            transfer=comparison(y[known], best[: len(y)][known], final),
        )
    net = metrics["matched"]["transfer"]["net"]
    report = dict(
        reference=59376537,
        protocol=sha256(REPORT / "service_protocol.json"),
        folds=folds,
        metrics=metrics,
        full_fit=net > max(0, metrics["cycled"]["transfer"]["net"]) and folds["4"]["net"] >= 0,
    )
    if report["full_fit"]:
        t, q = np.arange(len(y)), np.arange(len(y), len(ids))
        assert not np.intersect1d(g[t], g[q]).size
        p = fold("full", table, gates, t, q, ids, y)
        final = replay(best[q], p["direct"], p["matched"], 0.25, 1e-7)
        report["test_changes"] = int(((final >= 0.5) != (best[q] >= 0.5)).sum())
        freeze(
            ids[q],
            best[q],
            p["direct"],
            p["matched"],
            final,
            report,
            version="rank_first_service_exception_panel",
            weight=0.25,
        )
    (REPORT / "services.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v["transfer"]["net"] for k, v in metrics.items()}, report["full_fit"], flush=True)


if __name__ == "__main__":
    run()
