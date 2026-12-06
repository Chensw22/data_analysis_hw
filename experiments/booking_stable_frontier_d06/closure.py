"""Certify binary decisions across all monotone optima and whole-booking deletions."""

from itertools import product

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

EDGES = np.array([0.125, 0.25, 0.375, 0.4375, 0.5, 0.5625, 0.625, 0.75, 0.875])
WIDTH = 4
UNIT = 128


class Grid:
    def __init__(self, shape):
        self.shape = tuple(shape)
        self.size = int(np.prod(shape))
        nodes = np.arange(self.size).reshape(shape)
        left, right = [], []
        for axis in range(nodes.ndim):
            grid = np.moveaxis(nodes, axis, 0)
            left.extend(grid[:-1].ravel())
            right.extend(grid[1:].ravel())
        self.left = np.array(left, int)
        self.right = np.array(right, int)
        self.index = np.arange(self.size)
        self.rows = np.r_[self.left, np.full(self.size, self.size), self.index]
        self.cols = np.r_[self.right, self.index, np.full(self.size, self.size + 1)]

    def bounds(self, gain):
        positive, negative = gain.clip(0), (-gain).clip(0)
        capacity = np.r_[
            np.full(len(self.left), int(abs(gain).sum()) + 1), positive, negative
        ]
        n = self.size
        graph = coo_matrix(
            (capacity, (self.rows, self.cols)), shape=(n + 2, n + 2)
        ).tocsr()
        flow = maximum_flow(graph, n, n + 1)
        residual = graph - flow.flow
        residual.eliminate_zeros()
        selected = breadth_first_order(
            residual, n, directed=True, return_predecessors=False
        )
        excluded = breadth_first_order(
            residual.T.tocsr(), n + 1, directed=True, return_predecessors=False
        )
        lower, upper = np.zeros(n, bool), np.ones(n, bool)
        lower[selected[selected < n]] = True
        upper[excluded[excluded < n]] = False
        optimal = positive.sum() - flow.flow_value
        assert gain[lower].sum() == gain[upper].sum() == optimal
        assert np.all(~lower | upper)
        return lower, upper


def codes(center, pair):
    pos = np.searchsorted(EDGES, center, side="right")
    extra = np.minimum(np.floor(pair * WIDTH).astype(int), WIDTH - 1)
    assert extra.min() >= 0 and extra.max() < WIDTH
    return np.ravel_multi_index(
        (pos, extra[:, 0], extra[:, 1]), (len(EDGES) + 1, WIDTH, WIDTH)
    ), pos


def prior(full):
    edges = np.r_[0, EDGES, 1]
    center = (edges[1:] + edges[:-1]) / 2
    raw = 4 * (2 * center - 1) * UNIT
    np.testing.assert_array_equal(raw, raw.astype(int))
    return np.repeat(raw.astype(int), WIDTH**2) if full else raw.astype(int) * WIDTH**2


def deletion_vectors(code, labels, groups):
    order = np.argsort(groups, kind="stable")
    books = np.split(order, np.flatnonzero(np.diff(groups[order])) + 1)
    events = (code + 1) * np.where(labels, 1, -1)
    return {tuple(sorted(events[rows].tolist())) for rows in books}


def certify(grid, base, code, labels, groups):
    y = np.where(labels, UNIT, -UNIT)
    gain = base + np.bincount(code, weights=y, minlength=grid.size).astype(int)
    lower, upper = grid.bounds(gain)
    deletions = deletion_vectors(code, labels, groups)
    for signature in sorted(deletions):
        values = np.array(signature)
        drop = gain.copy()
        np.add.at(drop, abs(values) - 1, -UNIT * np.sign(values))
        lo, hi = grid.bounds(drop)
        lower &= lo
        upper |= hi
    return np.stack((lower, ~upper)), len(deletions)


def verify():
    rng = np.random.default_rng(8401)
    grid = Grid((2, 3))
    assignments = np.array(list(product((False, True), repeat=grid.size)))
    feasible = assignments[
        (~assignments[:, grid.left] | assignments[:, grid.right]).all(1)
    ]
    for _ in range(20):
        gain = rng.integers(-2, 3, grid.size)
        value = feasible @ gain
        opt = feasible[value == value.max()]
        lo, hi = grid.bounds(gain)
        np.testing.assert_equal(lo, opt.all(0))
        np.testing.assert_equal(hi, opt.any(0))
    c = rng.integers(0, 6, 14)
    groups = np.array([0, 0, 1, 2, 3, 3, 3, 4, 4, 5, 5, 5, 5, 6])
    y = rng.integers(0, 2, len(c))
    base = np.array([0, 2, -2, 0, 3, -3]) * UNIT
    cert, _ = certify(grid, base, c, y, groups)
    optima = []
    for g in (-1, *np.unique(groups)):
        rows = groups != g
        loss = (feasible[:, c[rows]] != y[rows]).sum(1) * UNIT - feasible @ base
        optima.append(feasible[loss == loss.min()])
    feasible_union = np.vstack(optima)
    np.testing.assert_equal(
        cert, np.stack((feasible_union.all(0), ~feasible_union.any(0)))
    )
