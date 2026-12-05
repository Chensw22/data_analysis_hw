"""Learn from the change in donor votes after a second step through the training-booking graph."""

from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.local_receipt_geometry_d05.run import ART, main


def weighted_vote(values, distance):
    weights = np.exp(-np.square(distance / distance[:, -1:].clip(1e-8)))
    return (0.5 + np.sum(weights * values, axis=1)) / (1 + weights.sum(axis=1))


def two_hops(z, donors, y, ask):
    cloud, labels = z[donors], y[donors]
    tree = cKDTree(cloud)
    d, j = tree.query(cloud, k=17)
    # Drop the origin by index, even when many distinct bookings have identical coordinates.
    keep = j != np.arange(len(cloud))[:, None]
    keep &= keep.cumsum(axis=1) <= 16
    assert (keep.sum(axis=1) == 16).all()
    d, j = d[keep].reshape(-1, 16), j[keep].reshape(-1, 16)
    onward = weighted_vote(labels[j], d)
    distance, near = tree.query(z[ask], k=16)
    first = weighted_vote(labels[near], distance)

    rng = np.random.default_rng(441)
    displaced = np.empty(len(cloud), int)
    for label in (0, 1):
        rows = np.flatnonzero(labels == label)
        for cell in np.array_split(rows[np.argsort(d[rows, -1], kind="stable")], 10):
            order = rng.permutation(cell)
            displaced[order] = np.roll(order, 1)
    assert (labels[displaced] == labels).all() and (displaced != np.arange(len(labels))).all()

    def evidence(second):
        delta = logit(weighted_vote(second[near], distance)) - logit(first)
        return np.column_stack([delta, -delta])

    return evidence(onward), evidence(onward[displaced])


if __name__ == "__main__":
    with threadpool_limits(1):
        main(
            measure=two_hops,
            out=ART / "booking_neighbor_walk_d05",
            version="rank_first_booking_neighbor_walk",
            control="displaced onward votes",
            method="Use one training representative per booking. Compare a direct Gaussian-weighted 16-donor vote with a second step from every selected donor to its own 16 distinct nearest donor bookings. A donor cannot vote for itself on this step. Compute the change in log odds at the query and rank both signs against disjoint outcome-specific calibration bookings. Add the ranks to the frozen radial readout, with both calibration/readout directions averaged. The control keeps each first-step neighborhood, donor label and radius decile fixed and permutes the donor's onward probability within that cell. No held booking or test passenger participates as a bridge.",
        )
