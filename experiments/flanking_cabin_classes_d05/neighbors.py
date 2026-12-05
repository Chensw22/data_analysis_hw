"""Locate the two labeled cabins flanking a passenger, outside their booking."""

import numpy as np


def lookup(x, ids, y, t, targets):
    deck = x.Deck.fillna("?").astype(str).to_numpy()
    side = x.Side.fillna("?").astype(str).to_numpy()
    cabin = x.CabinNumber.to_numpy(float)
    group = ids.astype("U4")
    zones = np.char.add(deck.astype(str), side.astype(str))
    valid = np.isfinite(cabin) & (deck != "?") & (side != "?")
    result = np.full((2, len(targets)), 3, int)
    neighbors = np.full((len(targets), 2), -1, int)
    rng = np.random.default_rng(491)
    for zone in np.unique(zones[t[valid[t]]]):
        rows = t[(zones[t] == zone) & valid[t]]
        unique, first = np.unique(cabin[rows], return_index=True)
        donors = rows[first]
        perm = rng.permutation(y[donors])
        selected = np.flatnonzero((zones[targets] == zone) & valid[targets])
        for j in selected:
            person = targets[j]
            lower = np.searchsorted(unique, cabin[person], side="left") - 1
            higher = np.searchsorted(unique, cabin[person], side="right")
            while lower >= 0 and group[donors[lower]] == group[person]:
                lower -= 1
            while higher < len(unique) and group[donors[higher]] == group[person]:
                higher += 1
            if lower < 0 or higher >= len(unique):
                continue
            pair = [lower, higher]
            neighbors[j] = donors[pair]
            result[0, j] = y[donors[pair]].sum()
            result[1, j] = perm[pair].sum()
    good = neighbors[:, 0] >= 0
    assert np.isin(neighbors[good], t).all()
    assert (group[neighbors[good]] != group[targets[good], None]).all()
    np.testing.assert_array_equal(result[0, good], y[neighbors[good]].sum(1))
    return result, neighbors
