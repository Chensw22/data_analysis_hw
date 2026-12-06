"""Unsupervised monotone lane alignment and strictly cross-deck residual transfer."""

import numpy as np

LANES = tuple(d + s for d in "ABCDEFG" for s in "PS")
DEST = ("TRAPPIST-1e", "55 Cancri e", "PSO J318.5-22")
GRID = np.linspace(0, 1, 25)


def path(profile, atlas):
    n = len(GRID)
    loss = np.full((n, n), np.inf)
    prev = np.full((n, n, 2), -1, int)
    loss[0, 0] = 0
    for i in range(1, n):
        for j in range(max(1, i - 4), min(n, i + 5)):
            end = ((profile[i] - atlas[j]) ** 2).mean() + 0.02 * ((i - j) / 4) ** 2
            for di, dj in ((1, 1), (1, 2), (2, 1)):
                a, b = i - di, j - dj
                if a < 0 or b < 0 or not np.isfinite(loss[a, b]):
                    continue
                mid = (((profile[i] + profile[a] - atlas[j] - atlas[b]) / 2) ** 2).mean()
                mid += 0.02 * ((i + a - j - b) / 8) ** 2
                value = loss[a, b] + (mid + end) * (di + dj) / 4 + 0.004 * (di != dj)
                if value < loss[i, j]:
                    loss[i, j], prev[i, j] = value, (a, b)
    i = j = n - 1
    pts = [(i, j)]
    while i > 0:
        i, j = prev[i, j]
        pts.append((i, j))
    u, v = np.asarray(pts[::-1]).T
    assert (u[0], v[0]) == (0, 0)
    mapped = np.interp(np.arange(n), u, GRID[v])
    slope = np.diff(mapped) / np.diff(GRID)
    assert slope.min() >= 0.5 - 1e-12 and slope.max() <= 2 + 1e-12
    return mapped


def geometry(raw, t, group_weights):
    deck, side = raw.Deck.to_numpy(str), raw.Side.to_numpy(str)
    lane = np.char.add(deck, side)
    berth = raw.CabinNumber.to_numpy(float)
    age = raw.Age.to_numpy(float) / 20
    cryo = raw.CryoSleep.map({"True": 1.0, "False": 0.0}).to_numpy()
    fees = raw[["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]].to_numpy(float)
    markers = np.column_stack([age, cryo, np.where(np.isfinite(fees), fees > 0, np.nan)])
    lin = np.full(len(raw), np.nan)
    spectra = {}
    for name in LANES:
        mask = (lane[t] == name) & np.isfinite(berth[t])
        rows = t[mask]
        if len(rows) < 75 or np.max(berth[rows]) <= 0:
            continue
        here = (lane == name) & np.isfinite(berth)
        lin[here] = np.clip(berth[here] / np.max(berth[rows]), 0, 1)
        observed = np.isfinite(markers[rows])
        w = group_weights[mask]
        g = np.exp(-0.5 * ((GRID[:, None] - lin[rows]) / 0.055) ** 2) * w
        denom = (w @ observed).clip(1e-12)
        data = np.nan_to_num(markers[rows])
        mean = (w @ data) / denom
        sd = np.sqrt(np.maximum((w @ (data ** 2)) / denom - mean ** 2, 0)).clip(0.15)
        smoothed = (g @ data) / (g @ observed).clip(1e-12)
        spectra[name] = (smoothed - mean) / sd
    coords = np.tile(lin, (3, 1))
    knots = np.full((len(LANES), 3, len(GRID)), np.nan)
    for sidecode in "PS":
        names = [k for k in spectra if k[-1] == sidecode]
        atlas = np.median(np.stack([spectra[k] for k in names]), axis=0)
        for name in names:
            k = LANES.index(name)
            direction = 1 if (ord(name[0]) - ord("A")) % 2 == 0 else -1
            maps = [GRID, path(spectra[name], atlas), path(np.roll(spectra[name], 8 * direction, axis=0), atlas)]
            rows = (lane == name) & np.isfinite(lin)
            for a, m in enumerate(maps):
                coords[a, rows] = np.interp(lin[rows], GRID, m)
                knots[k, a] = m
    return lane, coords, knots


def field(lanes, coord, t, q, weights, residual, fisher, groups, destination):
    effect = np.zeros(len(q))
    registration = np.full(len(q), np.nan)
    dest = np.full((len(q), len(DEST)), np.nan)
    for name in LANES:
        query = np.flatnonzero((lanes[q] == name) & np.isfinite(coord[q]))
        take = (lanes[t] != name) & (np.char.endswith(lanes[t], name[-1])) & np.isfinite(coord[t])
        rows = t[take]
        if not len(query) or not len(rows):
            continue
        dest_y = np.column_stack([destination[rows] == c for c in DEST])
        measure = np.column_stack([residual[take], fisher[take], np.ones(len(rows)), groups[rows], dest_y])
        for start in range(0, len(query), 128):
            v = query[start : start + 128]
            gap = (coord[q[v], None] - coord[rows]) / 0.05
            kernel = np.where(abs(gap) <= 3, np.exp(-0.5 * gap**2), 0) * weights[take]
            stats = kernel @ measure
            effect[v] = stats[:, 0] / (12 + stats[:, 1])
            have = stats[:, 2] > 0
            registration[v[have]] = stats[have, 3] / stats[have, 2]
            dd = stats[:, 4:].sum(1)
            have = dd > 0
            dest[v[have]] = stats[have, 4:] / dd[have, None]
    return effect, registration, dest
