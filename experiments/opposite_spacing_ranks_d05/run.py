"""Measure whether the distance to opponents carries class-specific exclusion evidence."""

from functools import partial
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.local_receipt_geometry_d05.run import ART, main


def exclusion(cal, ask, labels, state, query_state, *, real):
    out = np.empty_like(ask)
    for label in (0, 1):
        observed = labels == label
        expected = np.empty(len(cal))
        for name in np.unique(state):
            cell = state == name
            expected[cell] = observed[cell].mean()
        for name in np.unique(query_state):
            pool = state == name
            if (observed & pool).sum() < 24:
                pool = np.ones(len(cal), dtype=bool)
            weight = (observed if real else expected)[pool]
            radius = cal[pool, 1 - label]
            order = np.argsort(radius, kind="stable")
            mass = np.r_[0, np.cumsum(weight[order])]
            np.testing.assert_allclose(mass[-1], observed[pool].sum(), atol=1e-8)
            select = query_state == name
            position = np.searchsorted(radius[order], ask[select, 1 - label], side="right")
            out[select, label] = np.log((1 + mass[position]) / (1 + mass[-1]))
    return np.c_[np.ones(len(ask)), out]


if __name__ == "__main__":
    with threadpool_limits(1):
        main(
            measure=None,
            calibrators=(partial(exclusion, real=True), partial(exclusion, real=False)),
            out=ART / "opposite_spacing_ranks_d05",
            version="rank_first_opposite_spacing_ranks",
            control="calibration with displaced class membership",
            method="For each candidate class, estimate the percentile of the spacing to the opposite donor class among actual calibration bookings of the candidate class. This measures distance from opponents in addition to the scored readout's two within-class spacings. Fit both added rank coefficients jointly on the held readout bookings, in both calibration directions. The comparison uses the exact expected calibration class weights under arbitrary within-planet-and-sleep label permutations, preserving class counts, sparse-cell pooling, smoothing and both input spacings.",
        )
