"""Build directed input pairs for CatBoost's undirected passenger neighborhoods."""

from collections import defaultdict
from itertools import combinations, product
import numpy as np
import pandas as pd


def pair(a, b):
    return (a, b) if a < b else (b, a)


def directed(edges):
    assert all(a < b for a, b in edges)
    return np.asarray(sorted(edges | {(b, a) for a, b in edges}), dtype=np.int32).reshape(-1, 2)


def construct(x, groups):
    cabins = {}
    slots = {}
    booking = set()
    for rows in pd.Series(groups).groupby(groups, sort=True).indices.values():
        booking.update(combinations(rows.tolist(), 2))
    for key, rows in x.groupby(["Deck", "Side", "CabinNumber"], sort=True, observed=True).indices.items():
        slot = len(cabins)
        slots[key] = slot
        cabins[slot] = rows.tolist()
    cabin_bookings = {k: set(groups[rows]) for k, rows in cabins.items()}
    backbone = set(booking)
    true_pairs = set()
    buckets = defaultdict(list)
    for (deck, side, number), a in slots.items():
        backbone.update(combinations(cabins[a], 2))
        b = slots.get((deck, side, number + 1))
        if b is None:
            continue
        true_pairs.add((a, b))
        if cabin_bookings[a].isdisjoint(cabin_bookings[b]):
            buckets[deck, side, len(cabins[a]), len(cabins[b])].append((a, b))

    sham = set(true_pairs)
    rng = np.random.default_rng(74641)
    switches = 0
    for pairs in buckets.values():
        order = rng.permutation(len(pairs))
        for j, k in zip(order[::2], order[1::2]):
            a, b = pairs[j]
            c, d = pairs[k]
            first, second = pair(a, d), pair(c, b)
            if len({a, b, c, d}) < 4 or first in sham or second in sham or first in true_pairs or second in true_pairs:
                continue
            if not cabin_bookings[a].isdisjoint(cabin_bookings[d]) or not cabin_bookings[c].isdisjoint(cabin_bookings[b]):
                continue
            sham.remove((a, b))
            sham.remove((c, d))
            sham.update((first, second))
            switches += 1

    def expand(pairs):
        all_edges = backbone.copy()
        for a, b in pairs:
            all_edges.update(pair(i, j) for i, j in product(cabins[a], cabins[b]))
        return directed(all_edges)
    base, real, fake = directed(backbone), expand(true_pairs), expand(sham)
    degree = lambda edges: np.bincount(edges[:, 0], minlength=len(x))
    np.testing.assert_array_equal(degree(real), degree(fake))
    changed = set(map(tuple, real)) - set(map(tuple, fake))
    info = dict(rows=len(x), known_cabins=len(cabins), booking_edges=len(booking),
                backbone_edges=len(base)//2, physical_cabin_pairs=len(true_pairs),
                swapped_cabin_pairs=2*switches, union_edges=len(real)//2,
                undirected_real_edges_absent_from_sham=len(changed)//2,
                passengers_with_changed_neighbors=len({a for a, b in changed}),
                passengers_with_added_edges=int(np.sum(degree(real)>degree(base))),
                people_with_any_edge=int(np.sum(degree(real)>0)),
                degree_mismatches=int((degree(real)!=degree(fake)).sum()))
    return dict(backbone=base, real=real, sham=fake), info


def induced(edges, rows, n):
    inv = np.full(n, -1, dtype=np.int32)
    inv[rows] = np.arange(len(rows))
    local = inv[edges]
    return local[np.all(local >= 0, axis=1)]
