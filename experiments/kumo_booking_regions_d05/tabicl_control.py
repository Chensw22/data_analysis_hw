"""Reproduce a previously unneeded TabICL control arm on the frozen full-data plan."""

from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_nested_reliability_d04.run import native


def main(tag, c):
    x, y, ids, t, q, *_ = inputs(tag)
    a = ROOT / "artifacts"
    with np.load(a / "tabicl_label_sensitive_distance_d04" / f"{tag}_geometry.npz") as plan:
        np.testing.assert_array_equal(q, plan["q"])
        np.testing.assert_array_equal(t, plan["train"])
        s = plan["supports"][1, c]
        ask = q[plan["assignments"][1] == c]
    native(a / "kumo_booking_regions_d05" / f"{tag}_tabicl_control{c}.npz", x, y, ids, s, ask)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        main(sys.argv[1], int(sys.argv[2]))
