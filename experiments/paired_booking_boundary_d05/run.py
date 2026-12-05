"""Estimate local separating hyperplanes from mutually closest cross-class donor bookings."""

from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.local_receipt_geometry_d05.run import ART, main


def signed_margin(z, donors, labels, ask):
    negative, positive = (z[donors[labels[donors] == outcome]] for outcome in (0, 1))
    distance, right = cKDTree(positive).query(negative)
    _, left = cKDTree(negative).query(positive)
    matched = (left[right] == np.arange(len(negative))) & (distance > 1e-8)
    a, b = negative[matched], positive[right[matched]]
    length = distance[matched]
    assert len(length) >= 20
    centers = (a + b) / 2
    normal = (b - a) / length[:, None]
    np.testing.assert_allclose(np.sum(normal**2, axis=1), 1, atol=1e-6)
    _, near = cKDTree(centers).query(z[ask], k=8)
    delta = z[ask, None, :] - centers[near]
    displaced = np.empty(len(length), int)
    rng = np.random.default_rng(441)
    for cell in np.array_split(np.argsort(length, kind="stable"), 10):
        order = rng.permutation(cell)
        displaced[order] = np.roll(order, 1)
    assert np.all(displaced != np.arange(len(length)))

    def measure(direction):
        projection = np.einsum("nkd,nkd->nk", delta, direction[near])
        margin = np.median(2 * projection / length[near], axis=1)
        return np.column_stack([margin, -margin])

    return measure(normal), measure(normal[displaced])


if __name__ == "__main__":
    with threadpool_limits(1):
        main(
            measure=signed_margin,
            out=ART / "paired_booking_boundary_d05",
            version="rank_first_paired_booking_boundary",
            method="Pair mutually closest negative and positive donors in the frozen embedding, with one donor per booking. Each pair's perpendicular bisector is a local separating plane. At a query take the median of the signed distances to the eight nearest midpoints, normalized by half of each pair's length. Calibrate both directions of this margin on held bookings and add the two rank features to the frozen radial readout. Swap calibration and readout roles and average the log odds before transfer. The matched control displaces the oriented unit normals within pair-length decile while preserving every midpoint, pair length and queried neighbor.",
        )
