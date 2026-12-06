"""Reconstruct every stored margin from mapping bookings alone and audit booking isolation."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from experiments.cabin_potts_field_d06 import field
from experiments.cabin_potts_field_d06.run import layout
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/cabin_potts_readout_d06"
REPORT = ROOT / "reports" / OUT.name


def main():
    ids = np.concatenate([pd.read_csv(ROOT / f"data/official/{part}.csv", usecols=["PassengerId"])
                          .PassengerId.to_numpy(str) for part in ("train", "test")])
    side, cell, _ = layout(ids)
    keys, group, counts = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    checks = {}
    result = json.loads((REPORT / "results.json").read_text())
    have = result.get("historical", result["pilot"])["packets"] | result.get("repartitioned", {}).get("packets", {})
    for tag, receipt in have.items():
        path = OUT / f"{tag}.npz"
        assert sha256(path) == receipt["sha256"]
        with np.load(path) as packet:
            t, q, role = packet["t"], packet["q"], packet["role"]
            np.testing.assert_array_equal(ids[q], packet["ids"])
            np.testing.assert_array_equal(ids[t], packet["train_ids"])
            checked = 0
            for k in (0, 1):
                take = role == k
                src = t[take]
                map_groups, readout_groups, ask_groups = (set(group[r]) for r in (src, t[~take], q))
                inner = packet["inner"][k, take]
                g0, g1 = (set(group[src[inner == j]]) for j in (0, 1))
                assert not g0 & g1 and (g0 | g1) == map_groups
                assert not (map_groups & readout_groups or map_groups & ask_groups or readout_groups & ask_groups)
                assert (packet["inner"][k, ~take] == -1).all()
                labels, teacher = packet["train_y"][take], packet["teacher"][take]
                for s in (0, 1):
                    included = side[src] == s
                    rows = src[included]
                    unary = field.unary_costs(cell[rows], labels[included], teacher[included], 1 / counts[group[rows]])
                    for a, mode in enumerate(field.MODES):
                        _, pinned = field.mincuts(unary, field.edges(field.DECKS, field.BINS, mode))
                        np.testing.assert_array_equal(pinned[:, 0] - pinned[:, 1], packet["gaps"][k, a, s])
                        checked += len(pinned)
            checks[tag] = {"exact_signed_energy_gaps": checked, "shared_bookings": 0}
    (REPORT / "map_audit.json").write_text(json.dumps({"checked": checks, "result_sha256": sha256(REPORT / "results.json")},
                                                        indent=2) + "\n")


if __name__ == "__main__":
    main()
