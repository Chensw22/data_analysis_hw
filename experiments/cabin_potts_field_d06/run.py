"""Test aligned piecewise-constant exposure fields on two whole-booking partitions."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.booking_shared_shock_d06.run import inputs
from experiments.cabin_potts_field_d06 import field
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

ART = ROOT / "artifacts"
OUT = ART / "cabin_potts_field_d06"
REPORT = ROOT / "reports" / OUT.name
PROTOCOL = REPORT / "protocol.json"
FEES = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
TRANSFER = 0.25


def layout(ids):
    cols = ["PassengerId", "Cabin", "HomePlanet", "CryoSleep", *FEES]
    raw = pd.concat([pd.read_csv(ROOT / f"data/official/{part}.csv", usecols=cols)
                     for part in ("train", "test")], ignore_index=True)
    np.testing.assert_array_equal(raw.PassengerId, ids)
    pos = raw.Cabin.str.extract(r"^([A-G])/(\d+)/(P|S)$")
    number = pd.to_numeric(pos[1])
    maxima = number.groupby([pos[0], pos[2]]).transform("max").clip(lower=1)
    interval = np.minimum((number / maxima * field.BINS).fillna(0).astype(int), field.BINS - 1)
    deck = pos[0].map({d: j for j, d in enumerate("ABCDEFG")})
    side = pos[2].map({"P": 0, "S": 1}).fillna(-1).to_numpy(int)
    cell = (deck * field.BINS + interval).fillna(-1).to_numpy(int)
    earth = (raw.HomePlanet.eq("Earth") & raw.CryoSleep.eq(True) & raw[FEES].eq(0).all(axis=1)).to_numpy()
    return side, cell, earth


def inner_check(tag, group):
    path = (ART / "independent_booking_partition_d05" / f"fold{tag[3:]}.npz" if tag.startswith("alt")
            else ART / "tabicl_support_prevalence_d04" / f"{tag}_teacher.npz")
    with np.load(path) as z:
        inner = z["inner"]
    assert len(inner) == len(group) and len(np.unique(inner)) == 3
    assert len(np.unique(np.column_stack((group, inner)), axis=0)) == len(np.unique(group))


def run_fold(tag, ids, y, center, side, cell, group, whole):
    t, q, pt, pq, parent, sources = inputs(tag, ids, y, center)
    assert not np.intersect1d(group[t], group[q]).size
    np.testing.assert_array_equal(np.bincount(group[t], minlength=len(whole))[group[t]], whole[group[t]])
    inner_check(tag, group[t])
    energies = np.zeros((len(field.MODES), 2, field.DECKS * field.BINS, 2))
    unary = np.zeros(energies.shape[1:])
    for s in (0, 1):
        train = side[t] == s
        rows = t[train]
        unary[s] = field.unary_costs(cell[rows], y[rows], pt[train], 1 / whole[group[rows]])
        for k, mode in enumerate(field.MODES):
            _, energies[k, s] = field.mincuts(unary[s], field.edges(field.DECKS, field.BINS, mode))
    with_cabin = side[q] >= 0
    margins = energies[:, :, :, 0] - energies[:, :, :, 1]
    delta = field.AMPLITUDE * np.tanh(margins / 2)
    native = np.broadcast_to(pq, (len(field.MODES), len(q))).copy()
    queries = q[with_cabin]
    native[:, with_cabin] = expit(logit(np.clip(pq[with_cabin], 1e-7, 1 - 1e-7))
                                   + delta[:, side[queries], cell[queries]])
    moved = replay(parent, native[0], native[1:], TRANSFER, 1e-7)
    np.testing.assert_array_equal(moved[:, ~with_cabin] >= .5, np.broadcast_to(parent[~with_cabin] >= .5,
                                                                              (2, (~with_cabin).sum())))
    path = OUT / f"{tag}.npz"
    np.savez_compressed(path, ids=ids[q], t=t, q=q, train_target=y[t], query_teacher=pq, parent=parent,
                        native=native, moved=moved, unary=unary, pinned=energies,
                        cell=cell[q], side=side[q], modes=field.MODES, source=sources, protocol=sha256(PROTOCOL))
    with np.load(path) as z:
        np.testing.assert_array_equal(z["ids"], ids[z["q"]])
        np.testing.assert_array_equal(replay(z["parent"], z["native"][0], z["native"][1:], TRANSFER, 1e-7),
                                      z["moved"])
    return q, np.vstack((pq, parent, native, moved)), sha256(path)


def summarize(y, panel, mask):
    p = panel[:, mask]
    pairs = {"lane_vs_teacher": (0, 2), "aligned_vs_teacher": (0, 3), "shifted_vs_teacher": (0, 4),
             "aligned_vs_lane": (2, 3), "shifted_vs_lane": (2, 4), "aligned_vs_shifted": (4, 3),
             "transfer": (1, 5), "control_transfer": (1, 6), "align_vs_control_transfer": (6, 5)}
    return {key: comparison(y[mask], p[a], p[b]) for key, (a, b) in pairs.items()}


def evaluate(prefix, ids, y, center, side, cell, earth, group, whole, known, late):
    n = len(y)
    panel = np.full((7, n), np.nan)
    fold_index = np.full(n, -1)
    files = {}
    for j in range(5):
        tag = f"{prefix}{j}"
        q, pred, digest = run_fold(tag, ids, y, center, side, cell, group, whole)
        assert np.all(fold_index[q] < 0)
        fold_index[q] = j
        panel[:, q] = pred
        files[tag] = digest
        print(tag, len(q), flush=True)
    observed = fold_index >= 0
    np.testing.assert_array_equal(observed, np.ones(n, bool) if prefix == "alt" else known)
    assert np.isfinite(panel[:, observed]).all()
    masks = {"overall": observed, "common_rows": known, "observed_cabin": observed & (side[:n] >= 0),
             "earth_sleep_zero": observed & earth[:n], "historical_later": late, "fold4": fold_index == 4,
             "historical_later_earth": late & earth[:n], "fold4_earth": (fold_index == 4) & earth[:n]}
    return {"scores": {k: summarize(y, panel, mask) for k, mask in masks.items()},
            "folds": {str(k): summarize(y, panel, fold_index == k) for k in range(5)},
            "packets": files}


def main():
    OUT.mkdir(exist_ok=True)
    small = field.check()
    ids, y, members, known, late = load_members()
    center = members.mean(axis=0)
    side, cell, earth = layout(ids)
    _, group, whole = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    data = ids, y, center, side, cell, earth, group, whole, known, late
    hist, alt = (evaluate(p, *data) for p in ("fold", "alt"))
    def win(report):
        d = report["scores"]["overall"]
        return d["transfer"]["net"] > max(0, d["control_transfer"]["net"])
    eligible = win(hist) and win(alt) and hist["scores"]["historical_later"]["transfer"]["net"] >= 0
    result = dict(protocol_sha256=sha256(PROTOCOL), enumeration=small, historical=hist, repartitioned=alt,
                  eligible=eligible)
    if eligible:
        q, full, digest = run_fold("full", ids, y, center, side, cell, group, whole)
        np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
        result["full_packet"] = digest
        result["full_changed"] = int(((full[5] >= .5) != (full[1] >= .5)).sum())
        pd.DataFrame({"PassengerId": ids[q], "Transported": full[5] >= .5}).to_csv(OUT / "submission.csv", index=False)
    (REPORT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    for r in (hist, alt):
        for s in ("overall", "earth_sleep_zero", "historical_later", "fold4"):
            m = r["scores"][s]
            print(s, [m[k]["net"] for k in ("aligned_vs_lane","shifted_vs_lane","transfer","control_transfer")])
    print("eligible", eligible)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
