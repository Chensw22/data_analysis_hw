"""Test whether paying companions share the same narrow pre-rounding budget."""

from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FEES = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]


def compare_pairs(total, active, left, right, weight):
    delta = np.abs(total[left] - total[right])
    # Each integer bill can hide an independent rounding error of up to half a unit.
    overlap = 2 * delta <= active[left] + active[right]
    broad = delta <= 0.05 * np.maximum(total[left], total[right])
    return [weight @ overlap, weight @ broad], overlap


def main():
    fields = ["PassengerId", "HomePlanet", "Age", "Cabin", *FEES]
    f = pd.concat(
        [pd.read_csv(ROOT / f"data/official/{s}.csv", usecols=fields) for s in ("train", "test")],
        ignore_index=True,
    )
    group = f.PassengerId.str[:4]
    fees = f[FEES]
    active = fees.gt(0).sum(axis=1).to_numpy()
    usable = fees.notna().all(axis=1) & (active > 0)
    group_paid = usable.groupby(group).transform("sum")
    eligible = usable & (group_paid >= 2)
    total = fees.sum(axis=1).to_numpy()
    pairs = []
    weights = []
    for _, party in f[eligible].groupby(group[eligible]):
        edges = list(combinations(party.index.to_numpy(), 2))
        pairs.extend(edges)
        weights.extend([1 / len(edges)] * len(edges))
    left, right = np.asarray(pairs).T
    weights = np.asarray(weights)
    observed, shared = compare_pairs(total, active, left, right, weights)
    strata = pd.DataFrame(
        dict(
            planet=f.HomePlanet.groupby(group).transform("first").fillna("?"),
            deck=f.Cabin.str[0].fillna("?"),
            age=pd.cut(f.Age, [-1, 12, 24, 44, 100], labels=False).fillna(-1),
            positive=active,
            retail=fees[["FoodCourt", "ShoppingMall"]].gt(0).any(axis=1),
        )
    )
    cells = [g.index.to_numpy() for _, g in strata[eligible].groupby(list(strata)) if len(g) >= 2]
    movable = sum(len(c) for c in cells)
    rng = np.random.default_rng(441)
    null = []
    for _ in range(999):
        shuffled = total.copy()
        for cell in cells:
            shuffled[cell] = total[rng.permutation(cell)]
        values, _ = compare_pairs(shuffled, active, left, right, weights)
        null.append(values)
    null = np.asarray(null)
    arms = ("rounding_interval_overlap", "within_five_percent")
    result = {
        name: dict(
            observed_party_weight=float(observed[j]),
            null_mean=float(null[:, j].mean()),
            null_95pct=np.quantile(null[:, j], [0.025, 0.975]).tolist(),
            one_sided_randomization_p=float((1 + (null[:, j] >= observed[j]).sum()) / 1000),
        )
        for j, name in enumerate(arms)
    }
    report = dict(
        method="Use complete positive receipts from parties with at least two payers. Give each booking a total weight of one across all passenger pairs. The primary statistic is overlap of both total-budget intervals when each positive service has a rounding error of at most half an integer. A secondary comparison allows a 5% relative difference. Randomize totals within home planet, recorded deck, age band, service count and retail-use cells among the same eligible passengers, with seed 441 and 999 replicates. No outcome labels or leaderboard scores enter the test.",
        eligible=int(eligible.sum()),
        movable=movable,
        pairs=len(pairs),
        bookings=int(round(weights.sum())),
        pairs_with_overlapping_intervals=int(shared.sum()),
        results=result,
    )
    path = ROOT / "reports/cabin_slot_matching_d04/booking_budgets.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(report["bookings"], report["pairs"], result)


if __name__ == "__main__":
    main()
