"""Binary Potts min-marginals on one side of the ship, in negative-log-likelihood units."""
from itertools import product

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from scipy.special import logit

SCALE = 1_000_000
BINS = 16
DECKS = 7
AMPLITUDE = 0.5
MODES = ("lane", "aligned", "shifted")


def edges(decks, bins, mode):
    assert mode in MODES
    links = []
    for deck in range(decks):
        for b in range(bins):
            cell = deck * bins + b
            if b + 1 < bins:
                links.append((cell, cell + 1, 1.0))
            if deck + 1 < decks and mode != "lane":
                offset = bins // 2 if mode == "shifted" else 0
                neighbor = (deck + 1) * bins + (b + offset) % bins
                links.append((cell, neighbor, 0.6))
    return links


def mincuts(unary, links):
    """Return the optimum and the two pinned optimum energies for every cell."""
    count = len(unary)
    source, sink = count, count + 1
    rows, cols = [], []
    capacities = []
    for i, j, penalty in links:
        rows.extend([i, j])
        cols.extend([j, i])
        capacities.extend([round(penalty * SCALE)] * 2)
    # Shifting each unary by its lower value preserves all optimal configurations.
    constants = unary.min(axis=1)
    costs = np.rint((unary - constants[:, None]) * SCALE).astype(np.int64)
    cells = np.arange(count)
    rows.extend([source] * count + list(cells))
    cols.extend(list(cells) + [sink] * count)
    capacities.extend(np.r_[costs[:, 0], costs[:, 1]])
    graph = csr_matrix((capacities, (rows, cols)), shape=(count + 2, count + 2), dtype=np.int64)
    # CSR construction preserves explicit zero terminal arcs for in-place pinning.
    arcs = {(int(row), int(graph.indices[k])): k
            for row in range(count + 2) for k in range(graph.indptr[row], graph.indptr[row + 1])}
    pin = int(graph.data.sum()) + 1
    assert pin + graph.data.max() < np.iinfo(np.int32).max
    best = maximum_flow(graph, source, sink).flow_value
    values = np.empty((count, 2))
    for cell in cells:
        # Minus lies on the sink side; charging cell->sink enforces minus.
        for state, arc in enumerate(((cell, sink), (source, cell))):
            index = arcs[arc]
            graph.data[index] += pin
            values[cell, state] = maximum_flow(graph, source, sink).flow_value
            graph.data[index] -= pin
    np.testing.assert_array_equal(values.min(axis=1), np.full(count, best))
    return best / SCALE + constants.sum(), values / SCALE + constants.sum()


def unary_costs(cells, target, teacher, weight):
    count = DECKS * BINS
    odds = logit(np.clip(teacher, 1e-7, 1 - 1e-7))
    scores = []
    for delta in (-AMPLITUDE, AMPLITUDE):
        v = odds + delta
        loss = np.logaddexp(0, v) - target * v
        scores.append(np.bincount(cells, weights=weight * loss, minlength=count))
    return np.stack(scores, axis=1)


def check():
    """Independent brute-force energies, including ties, isolated cells and swapped costs."""
    rng = np.random.default_rng(36021)
    maximum = 0.0
    evaluated = 0
    for decks, bins in ((1, 1), (1, 4), (2, 4), (3, 2)):
        n = decks * bins
        states = np.array(list(product([0, 1], repeat=n)))
        for mode in MODES:
            links = edges(decks, bins, mode)
            penalty = sum(w * (states[:, a] != states[:, b]) for a, b, w in links)
            for unary in (np.zeros((n, 2)), rng.uniform(0, 3, (n, 2)), rng.integers(0, 3, (n, 2))):
                costs = unary[np.arange(n), states].sum(axis=1) + penalty
                expected = np.array([[costs[states[:, i] == k].min() for k in range(2)] for i in range(n)])
                best, constrained = mincuts(unary, links)
                maximum = max(maximum, abs(best - costs.min()), np.abs(constrained - expected).max())
                np.testing.assert_allclose(constrained, expected, rtol=0, atol=n / SCALE)
                np.testing.assert_allclose(constrained[:, 0]-constrained[:, 1], expected[:, 0]-expected[:, 1],
                                           rtol=0, atol=n / SCALE)
                evaluated += 1
    assert maximum < 8 / SCALE
    return dict(instances=evaluated, max_abs_error_nats=float(maximum))
