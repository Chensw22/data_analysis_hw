"""Exact change of same-class nearest-neighbor log radii after adding a passenger."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from experiments.booking_spanning_tree_d05.run import permute
from experiments.local_receipt_geometry_d05.run import main
from scored_context_incumbent import ART

OUT = ART / "booking_density_insertion_d05"
EPS = 1e-6
METHOD = """In each transport class append the passenger to the distinct-booking donor cloud and compute the exact change in the sum of log eighth-neighbor radii (the distance-dependent part of a nearest-neighbor entropy estimate). It includes the new passenger's log radius and every existing donor whose eighth-neighbor radius decreases. Normalize the passenger's new radius by the typical eighth-neighbor radius among its neighbors, matching the incumbent scale. For the sham reassign intact seventh/eighth donor radii within 16 local spatial clusters and density halves; keep the passenger term and all distances fixed. Calibrate classwise ranks in both incumbent role assignments."""


def change(d, previous, radius):
    new = np.maximum(previous, np.minimum(radius, d))
    return (np.log(new + EPS) - np.log(radius + EPS)).sum(axis=1)


def measure(z, donors, y, ask):
    real = []
    control = []
    for label in (0, 1):
        cloud = z[donors[y[donors] == label]]
        distances = cKDTree(cloud).query(cloud, k=9)[0]
        previous, radius = distances[:, -2], distances[:, -1]
        order = permute(cloud, radius)
        genuine = []
        sham = []
        for i in range(0, len(ask), 256):
            d = cdist(z[ask[i : i + 256]], cloud)
            near = np.argpartition(d, 7, axis=1)[:, :8]
            qradius = np.take_along_axis(d, near, axis=1).max(axis=1)
            term = np.log((qradius + EPS) / (np.median(radius[near], axis=1) + EPS))
            genuine.append(term + change(d, previous, radius))
            sham.append(term + change(d, previous[order], radius[order]))
        real.append(np.concatenate(genuine))
        control.append(np.concatenate(sham))
    return np.column_stack(real), np.column_stack(control)


def verify():
    rng = np.random.default_rng(723)
    cloud = rng.normal(size=(30, 6))
    ask = np.r_[rng.normal(size=(10, 6)), cloud[:1]]
    tree = cKDTree(cloud)
    nearest = tree.query(cloud, k=9)[0]
    base = np.log(nearest[:, -1] + EPS).sum()
    d = cdist(ask, cloud)
    insertion = np.log(tree.query(ask, k=8)[0][:, -1] + EPS) + change(d, nearest[:, -2], nearest[:, -1])
    for ix, row in enumerate(ask):
        full = np.vstack([cloud, row])
        after = np.log(cKDTree(full).query(full, k=9)[0][:, -1] + EPS).sum()
        np.testing.assert_allclose(insertion[ix], after - base, atol=1e-12)


if __name__ == "__main__":
    with threadpool_limits(1):
        verify()
        main(
            measure=measure,
            out=OUT,
            version="rank_first_local_density_insertion",
            method=METHOD,
            control="locally permuted donor radii",
        )
