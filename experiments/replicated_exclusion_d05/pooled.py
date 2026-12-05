"""Calibrate opposite-donor distances without outcome labels on calibration bookings."""

from pathlib import Path
import sys
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.replicated_exclusion_d05.run import ART, mean_odds, rank_features, readout, spacing
from experiments.replicated_exclusion_d05.two_tails import main


def ranks(dist, c, tail, state):
    out = np.empty((len(tail), 2))
    for key in np.unique(state[tail]):
        pool = c[state[c] == key]
        if len(pool) < 24:
            pool = c
        mask = state[tail] == key
        for label in (0, 1):
            values = np.sort(dist[pool, 1 - label])
            count = np.searchsorted(values, dist[tail[mask], 1 - label], side="right")
            out[mask, label] = np.log((1 + count) / (1 + len(values)))
    return out


def estimate(z, roles, q, y, state):
    donor, cal, fit = roles
    rows = np.r_[cal, fit, q]
    true, off = spacing(z, donor, y, rows)
    rng = np.random.default_rng(441)
    sham_y = y.copy()
    for key in np.unique(state[donor]):
        cell = donor[state[donor] == key]
        sham_y[cell] = rng.permutation(y[cell])
    null, _ = spacing(z, donor, sham_y, rows)
    aa = np.arange(len(cal))
    bb = np.arange(len(cal), len(cal) + len(fit))
    qq = np.arange(len(cal) + len(fit), len(rows))
    native = []
    for c, f in ((aa, bb), (bb, aa)):
        tail = np.r_[f, qq]
        base = rank_features(true[c], true[tail], y[rows[c]], state[rows[c]], state[rows[tail]])
        designs = [base, *[np.c_[base, ranks(d, c, tail, state[rows])] for d in (true, null)]]
        native.append([readout(v, off[tail], y[rows[f]], len(f)) for v in designs])
    return mean_odds(*np.asarray(native))


if __name__ == "__main__":
    with threadpool_limits(1):
        main(
            measure=estimate,
            out=ART / "pooled_opponent_spacing_d05",
            version="rank_first_pooled_opponent_spacing",
            method="Add the lower-tail percentile of distance to each opposite donor class, calibrating it on ALL calibration bookings in the same planet and sleep state regardless of outcome. The original within-class rank features and voting offset remain genuine in every arm. To control the class information in the new geometry, reassign donor outcomes within each planet and sleep state and recompute the two spacing coordinates before pooling. Fit the full set of booking roles and two complementary half-sized sets, cross-fitting the readouts within each and averaging full and half-sized designs equally.",
        )
