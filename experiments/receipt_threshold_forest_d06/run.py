"""Evaluate a current-status threshold forest on two whole-booking assignments."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.receipt_threshold_forest_d06.forest import forecast, verify
from experiments.receipt_cross_partials_d05.run import partition
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/receipt_threshold_forest_d06"
REPORT = ROOT / "reports" / OUT.name


def design(ids):
    raw = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{p}.csv").drop(
                columns="Transported", errors="ignore"
            )
            for p in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(raw.PassengerId, ids)
    amounts = raw[
        ["RoomService", "Spa", "VRDeck", "FoodCourt", "ShoppingMall"]
    ].to_numpy(float)
    personal = amounts[:, :3].sum(1)
    retail = amounts[:, 3:].sum(1)
    eligible = (personal > 0) & (retail > 0) & np.isfinite(amounts).all(1)
    cabin = raw.Cabin.str.split("/", expand=True)
    cat = pd.concat(
        [raw[["HomePlanet", "Destination", "CryoSleep", "VIP"]], cabin[[0, 2]]], axis=1
    )
    matrix = np.column_stack(
        [
            pd.get_dummies(cat.astype("string").fillna("?")).to_numpy(float),
            pd.to_numeric(cabin[1]).fillna(-1),
            raw.Age.fillna(-1),
            raw.PassengerId.str[:4].map(raw.PassengerId.str[:4].value_counts()),
            np.log1p(personal + retail),
            amounts > 0,
            amounts[:, :3] / np.maximum(1, personal[:, None]),
            amounts[:, 3:] / np.maximum(1, retail[:, None]),
        ]
    )
    assert np.isfinite(matrix[eligible]).all()
    return matrix, np.log1p(retail) - np.log1p(personal), eligible


def fold(tag, ids, y, center, x, balance, eligible, *, output=OUT, prepare=None):
    t, q = get_rows(tag)
    group = ids.astype("U4")
    a, b = partition(ids, t, eligible)
    assert (
        not np.isin(group[a], group[b]).any() and not np.isin(group[t], group[q]).any()
    )
    valid = eligible[q]
    ask = q[valid]
    prior = (
        references(tag, ids, y, center)["four_model"]
        if tag.startswith("alt")
        else center[q]
    )
    p = np.broadcast_to(prior, (3, len(q))).copy()
    predictor, sources = (forecast, {}) if prepare is None else prepare(tag, ids, t, q)
    p[:, valid] = (
        predictor(x, balance, y, a, b, ask, 8134)
        + predictor(x, balance, y, b, a, ask, 7551)
    ) * 0.5
    moved = np.broadcast_to(prior, (2, len(q))).copy()
    moved[:, valid] = replay(prior[valid], p[0, valid], p[1:, valid], 0.25, 1e-7)
    path = output / f"{tag}.npz"
    np.savez_compressed(
        path,
        ids=ids[q],
        q=q,
        train_a=a,
        train_b=b,
        labels_a=y[a],
        labels_b=y[b],
        scope=valid,
        p=p,
        parent=prior,
        moved=moved,
        protocol=sha256(ROOT / "reports" / output.name / "protocol.json"),
        **sources,
    )
    with np.load(path) as z:
        check = replay(z["parent"], z["p"][0], z["p"][1:], 0.25, 1e-7)
        np.testing.assert_array_equal(check >= 0.5, z["moved"] >= 0.5)
    return q, p, prior, moved, sha256(path)


def evaluate(prefix, common, mask, late, fold_fn):
    ids, y, center, x, ratio, eligible = common
    native = np.full((3, len(y)), np.nan)
    moved = np.full((2, len(y)), np.nan)
    parent = np.full(len(y), np.nan)
    results = dict(files={})
    for k in range(5):
        tag = f"{prefix}{k}"
        q, p, base, transfer, digest = fold_fn(tag, *common)
        native[:, q] = p
        moved[:, q] = transfer
        parent[q] = base
        results["files"][tag] = digest
        print(tag, comparison(y[q], base, transfer[0])["net"], flush=True)
    np.testing.assert_array_equal(mask, np.isfinite(parent))
    for name, m in (
        ("overall", mask),
        ("later", late),
        ("mixed", mask & eligible[: len(y)]),
    ):
        results[name] = {
            arm: dict(
                native=comparison(y[m], native[0, m], native[j + 1, m]),
                transfer=comparison(y[m], parent[m], moved[j, m]),
            )
            for j, arm in enumerate(("real", "sham"))
        }
    return results


def main(fold_fn=fold, report_dir=REPORT, version="rank_first_receipt_threshold_forest"):
    verify()
    ids, y, members, known, late = load_members()
    common = (ids, y, members.mean(0), *design(ids))
    hist = evaluate("fold", common, known, late, fold_fn)
    alt = evaluate("alt", common, np.ones_like(known), late, fold_fn)

    def passes(d):
        r, s = [d["overall"][k]["transfer"]["net"] for k in ("real", "sham")]
        return r > max(0, s)

    native = hist["mixed"]["real"]["native"]
    eligible = (
        passes(hist)
        and passes(alt)
        and hist["later"]["real"]["transfer"]["net"] >= 0
        and (native["net"] > 0 or native["after_log_loss"] < native["before_log_loss"])
    )
    report = dict(
        protocol=sha256(report_dir / "protocol.json"),
        historical=hist,
        alternate=alt,
        eligible=eligible,
    )
    if eligible:
        q, p, base, moved, h = fold_fn("full", *common)
        report["full_sha256"] = h
        pred = replay(base, p[0], p[1], 0.25, 1e-7)
        np.testing.assert_array_equal(pred >= 0.5, moved[0] >= 0.5)
        freeze(
            ids[q],
            base,
            p[0],
            p[1],
            pred,
            report,
            version=version,
            weight=0.25,
        )
    (report_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print("eligible", eligible, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
