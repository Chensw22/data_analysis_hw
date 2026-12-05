"""Booking-excluded conditional empirical CDF of the observed receipt quantity."""

import numpy as np


def midranks(values, train, ask, cells, bookings):
    support = {}
    mine = {}
    for i in train:
        key = cells[i]
        support.setdefault(key, []).append(values[i])
        mine.setdefault((key, bookings[i]), []).append(values[i])
    support = {k: np.sort(v) for k, v in support.items()}
    mine = {k: np.sort(v) for k, v in mine.items()}
    empty = np.array([])

    def counts(v, x):
        return 0.5 * (np.searchsorted(v, x) + np.searchsorted(v, x, side="right"))

    count = np.empty(len(ask))
    n = np.empty(len(ask))
    for j, i in enumerate(ask):
        all_values = support.get(cells[i], empty)
        own = mine.get((cells[i], bookings[i]), empty)
        count[j] = counts(all_values, values[i]) - counts(own, values[i])
        n[j] = len(all_values) - len(own)
    assert (count >= 0).all() and (count <= n).all()
    return count, n


def ranked(values, t, ask, ids, home, face, count):
    g = ids.astype("U4")
    r = np.full(len(ask), 0.5)
    for cell, prior in (
        (np.zeros(len(ids), int), 1),
        (list(zip(home, count)), 32),
        (list(zip(home, face)), 24),
    ):
        below, n = midranks(values, t, ask, cell, g)
        r = (below + prior * r) / (n + prior)
    return r, np.searchsorted([0.25, 0.5, 0.75], r, side="right")
