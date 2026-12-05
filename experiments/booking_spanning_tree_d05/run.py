"""Exact change of each transport class's Euclidean spanning-tree length after query insertion."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from experiments.local_receipt_geometry_d05.run import main
from scored_context_incumbent import ART

OUT = ART / "booking_spanning_tree_d05"
METHOD = """For each transport class form a Euclidean minimum spanning tree on distinct donor bookings in the fixed TabICL geometry. Insert each passenger, computing the exact difference in total edge length. This equals its nearest donor distance minus the sum of savings when both components of an original Kruskal merge can be connected to the passenger before that merge. Normalize by the median eighth-neighbor radius of the eight nearest donors. The control permutes query-to-leaf distances within local spatial clusters and local density halves, preserving every individual distance, donor geometry and its full hierarchy. Use the existing class-spacing readout in both disjoint calibration/readout directions."""


def insertion(d, tree):
    rows, n = d.shape
    low = np.empty((2 * n - 1, rows))
    low[:n] = d.T
    savings = np.zeros(rows)
    for k, (a, b, h, _) in enumerate(tree):
        left, right = low[int(a)], low[int(b)]
        savings += np.maximum(h - np.maximum(left, right), 0)
        low[n + k] = np.minimum(left, right)
    return low[-1] - savings


def permute(cloud, radius):
    zones = KMeans(n_clusters=16, n_init=3, random_state=491).fit_predict(cloud)
    rng = np.random.default_rng(771)
    order = np.arange(len(cloud))
    for zone in np.unique(zones):
        rows = np.flatnonzero(zones == zone)
        for group in np.array_split(rows[np.argsort(radius[rows], kind="stable")], 2):
            if len(group) > 1:
                ring = rng.permutation(group)
                order[ring] = np.roll(ring, 1)
    np.testing.assert_array_equal(np.sort(order), np.arange(len(cloud)))
    return order


def measure(z, donors, y, ask):
    real = []
    sham = []
    for label in (0, 1):
        cloud = z[donors[y[donors] == label]]
        tree = linkage(cloud, method="single")
        radius = cKDTree(cloud).query(cloud, k=9)[0][:, -1]
        perm = permute(cloud, radius)
        arm = []
        control = []
        for start in range(0, len(ask), 512):
            d = cdist(z[ask[start : start + 512]], cloud)
            near = np.argpartition(d, 7, axis=1)[:, :8]
            scale = np.median(radius[near], axis=1).clip(1e-7)
            arm.append(insertion(d, tree) / scale)
            control.append(insertion(d[:, perm], tree) / scale)
        real.append(np.concatenate(arm))
        sham.append(np.concatenate(control))
    return np.column_stack(real), np.column_stack(sham)


def verify():
    rng = np.random.default_rng(482)
    for n, d in ((3, 2), (17, 4), (41, 7)):
        cloud = rng.normal(size=(n, d))
        ask = np.r_[rng.normal(size=(11, d)), cloud[:2]]
        tree = linkage(cloud, method="single")
        actual = insertion(cdist(ask, cloud), tree)
        expected = [
            linkage(np.vstack([cloud, q]), method="single")[:, 2].sum() - tree[:, 2].sum() for q in ask
        ]
        np.testing.assert_allclose(actual, expected, atol=1e-12)
    cloud = np.array([[0.0, 1.0], [0.0, -1.0], [-1.0, 0.0], [1.0, 0.0]])
    tree = linkage(cloud, method="single")
    center = np.zeros((1, 2))
    np.testing.assert_allclose(insertion(cdist(center, cloud), tree), [4 - 3 * np.sqrt(2)], atol=1e-12)


if __name__ == "__main__":
    with threadpool_limits(1):
        verify()
        main(
            measure=measure,
            out=OUT,
            version="rank_first_spanning_tree_insertion",
            method=METHOD,
            control="locally permuted tree leaves",
        )
