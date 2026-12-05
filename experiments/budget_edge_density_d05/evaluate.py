"""Compare class-conditional budget or allocation evidence on identical held bookings."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

FEES = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
OUT = ART / "budget_edge_density_d05"
REPORT = ROOT / "reports" / OUT.name


def roster(ids):
    frame = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{kind}.csv", usecols=["PassengerId", "HomePlanet", *FEES])
            for kind in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(frame.PassengerId, ids)
    fees = frame[FEES].to_numpy(float)
    total = fees.sum(1)
    personal = fees[:, [0, 3, 4]].sum(1)
    retail = fees[:, [1, 2]].sum(1)
    paid = np.isfinite(total) & (total > 0)
    mixed = paid & (personal > 0) & (retail > 0)
    alloc = np.divide(personal, total, out=np.zeros_like(total), where=mixed)
    return total, alloc, paid, mixed, (frame.HomePlanet == "Earth").fillna(False).to_numpy(bool)


def read(tag, kind, data, ids, y, t, q):
    alloc = kind == "allocation"
    v = data[1] if alloc else data[0]
    valid = data[3] if alloc else data[2]
    s = t[valid[t]]
    ix = q[valid[q]]
    suffix = "_allocation" if alloc else ""
    proto = "allocation_protocol.json" if alloc else "protocol.json"
    with np.load(OUT / f"{tag}{suffix}.npz") as z:
        for key, val in (("t", t), ("q", q), ("s", s), ("active", ix), ("ids", ids[ix]), ("labels", y[s])):
            np.testing.assert_array_equal(z[key], val)
        assert z["protocol"].item() == sha256(REPORT / proto)
        cuts = np.quantile(v[s], np.arange(1, 32) / 32)
        np.testing.assert_array_equal(z["cuts"], cuts)
        band = np.searchsorted(cuts, v[ix], side="right")
        np.testing.assert_array_equal(z["band"], band)
        train = z["training_band"]
        np.testing.assert_array_equal(train[0], np.searchsorted(cuts, v[s], side="right"))
        for c in (0, 1):
            np.testing.assert_array_equal(np.sort(train[0, y[s] == c]), np.sort(train[1, y[s] == c]))
        logmass = z["logmass"]
        np.testing.assert_allclose(np.exp(logmass).sum(3), 1, atol=1e-12)
        local = np.take_along_axis(logmass, band[None, None, :, None], axis=3)[..., 0]
        base = np.tile(z["base"], (2, 1))
        direct = odds(z["direct"]) - odds(base)
        density = local[:, 1] - local[:, 0]
        delta = np.stack([shared_delta(direct, density), direct, density])
        diag = dict(
            swapped_fraction=float((train[0] != train[1]).mean()),
            cycle_rms=z["cycle"].mean(axis=(1, 2)).tolist(),
        )
    return ix, base, expit(odds(base) + delta), local, diag


def evaluate(
    kind,
    reader,
    out,
    report_dir,
    protocol,
    methods,
    version,
    suffix="",
    *,
    outcome_comparison=False,
    paid=None,
):
    ids, y, parent, known, later = load_booking_conformity()
    data = roster(ids)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    old = np.full((2, len(y)), np.nan)
    score = old.copy()
    native, held = (np.full((len(methods), 2, len(y)), np.nan) for _ in range(2))
    report = dict(reference=59376537, protocol=sha256(report_dir / protocol), folds={}, diagnostics={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        ix, a, b, logs, d = reader(f"fold{k}", kind, data, ids, y, t, q)
        old[:, ix], native[:, :, ix] = a, b
        held[:, :, q] = parent[q]
        held[:, :, ix] = replay(parent[ix], a, b, 0.25, 1e-7)
        score[:, ix] = logs[:, y[ix].astype(int), np.arange(len(ix))]
        report["folds"][str(k)] = comparison(y[q], parent[q], held[0, 0, q])
        report["diagnostics"][str(k)] = d
    active = np.isfinite(old[0])
    uses_paid = kind == "budget" if paid is None else paid
    population = data[2] if uses_paid else data[3]
    np.testing.assert_array_equal(active, known & population[: len(y)])
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    for label, mask in (
        ("overall", known),
        ("later", later),
        ("eligible", active),
        ("earth_paid", active & data[4][: len(y)]),
    ):
        subset = mask & active
        report[label] = {
            name: {
                arm: dict(
                    native=comparison(y[subset], old[j, subset], native[i, j, subset]),
                    transfer=comparison(y[mask], parent[: len(y)][mask], held[i, j, mask]),
                )
                for j, arm in enumerate(("real", "permuted"))
            }
            for i, name in enumerate(methods)
        }
    loss = -score[:, active].mean(1)
    report["held_outcome_log_loss" if outcome_comparison else "held_observation_log_loss"] = loss.tolist()
    m = methods[0]
    p, n = [d["transfer"]["net"] for d in report["overall"][m].values()]
    native_quality = report["eligible"][m]["real"]["native"]
    quality = (
        (native_quality["net"] > 0 or native_quality["after_log_loss"] < native_quality["before_log_loss"])
        if outcome_comparison
        else loss[0] < loss[1]
    )
    report["full_fit"] = bool(
        p > max(0, n) and report["later"][m]["real"]["transfer"]["net"] >= 0 and quality
    )
    if report["full_fit"] and (out / f"full{suffix}.npz").is_file():
        q = np.arange(len(y), len(ids))
        t = np.arange(len(y))
        ix, a, b, _, _ = reader("full", kind, data, ids, y, t, q)
        old = parent[q].copy()
        new = old.copy()
        old[ix - len(y)], new[ix - len(y)] = a[0], b[0, 0]
        pred = replay(parent[q], old, new, 0.25, 1e-7)
        report.update(eligible_test=len(ix), changed=int(((pred >= 0.5) != (parent[q] >= 0.5)).sum()))
        freeze(ids[q], parent[q], old, new, pred, report, version=version, weight=0.25)
    (report_dir / f"{kind}_results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(kind, p, n, loss, report["full_fit"], flush=True)


if __name__ == "__main__":
    for kind in sys.argv[1:]:
        alloc = kind == "allocation"
        evaluate(
            kind,
            read,
            OUT,
            REPORT,
            "allocation_protocol.json" if alloc else "protocol.json",
            ("shared", "direct", "density"),
            "rank_first_allocation_edge_density" if alloc else "rank_first_budget_edge_density",
            "_allocation" if alloc else "",
        )
