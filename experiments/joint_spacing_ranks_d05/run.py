"""Compare joint calibration ranks of class spacings to the product of their exact marginals."""

from functools import partial
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.local_receipt_geometry_d05.run import ART, main


def ranks(cal, ask, labels, state, query_state, *, paired):
    out = np.empty_like(ask)
    for label in (0, 1):
        for name in np.unique(query_state):
            mask = (labels == label) & (state == name)
            if mask.sum() < 24:
                mask = labels == label
            reference = cal[mask]
            q = np.flatnonzero(query_state == name)
            for start in range(0, len(q), 128):
                rows = q[start : start + 128]
                near = ask[rows, label, None] <= reference[:, label]
                far = ask[rows, 1 - label, None] >= reference[:, 1 - label]
                if paired:
                    count = (near & far).sum(axis=1)
                else:
                    count = near.sum(axis=1) * far.mean(axis=1)
                out[rows, label] = np.log((1 + count) / (len(reference) + 1))
    assert np.isfinite(out).all()
    return np.c_[np.ones(len(ask)), out]


if __name__ == "__main__":
    with threadpool_limits(1):
        main(
            measure=None,
            calibrators=(partial(ranks, paired=True), partial(ranks, paired=False)),
            out=ART / "joint_spacing_ranks_d05",
            version="rank_first_joint_booking_spacing",
            control="independent marginal spacings",
            method="For a proposed class, count calibration bookings whose same-class donor spacing is at least the query spacing and whose opposite-class spacing is at most the query's. Pool sparse planet and sleep cells as in the scored readout. Compute the two new log ranks with one pseudo-observation and concatenate them with the old marginal ranks. The matched control uses the exact expected joint count across all within-class, within-cell permutations of the two observed spacings, preserving both margins, sample size and smoothing. Average the predictions from both disjoint calibration/readout role assignments and transfer one quarter of the log-odds change against the original native readout.",
        )
