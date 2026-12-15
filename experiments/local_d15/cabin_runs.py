"""Test cabin run length and interior depth conditional on immediate neighbors."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import adjacent_solo as adj
from experiments.local_d14.roster_contrasts import FEES
from experiments.local_d15 import cabin_transfer as ct, restored_neighbors as rn, stage_calibration as sc

PROTOCOL = "40ee03e6"
NAMES = ("run", "length", "sides", "direction", "original", "quadratic")


def design(x, g, registered):
    assert "Transported" not in x
    u = np.zeros((len(g), 3))
    mask = np.zeros(len(g), bool)
    port = np.zeros(len(g), bool)
    quadratic = np.zeros(len(g))
    for side in ("P", "S"):
        _, pool = adj.field(x, g, side, min_age=None)
        z, adult = adj.field(x, g, side)
        cabin = x.CabinNumber.fillna(-1).to_numpy(int)
        pos = np.sort(cabin[pool])
        assert np.all(np.diff(pos) > 0)
        border = np.r_[0, np.where(np.diff(pos) > 1)[0] + 1, len(pos)]
        i = np.flatnonzero(registered & adult)
        mask[i] = True
        port[i] = side == "P"
        rank = np.searchsorted(pos, cabin[i])
        section = np.searchsorted(border, rank, side="right") - 1
        left = rank - border[section]
        right = border[section + 1] - rank - 1
        np.testing.assert_array_equal(cabin[i] - left, pos[border[section]])
        np.testing.assert_array_equal(cabin[i] + right, pos[border[section + 1] - 1])
        near = (left > 0).astype(int) + (right > 0)
        np.testing.assert_array_equal(near, 1 - z[i])
        total = 1 + left + right
        V = np.c_[np.log2(total), np.minimum(left, right), (right - left) / total]
        quadratic[i] = z[i] ** 2 - np.mean(z[i] ** 2)
        for k in range(3):
            j = near == k
            u[i[j]] = V[j] - V[j].mean(0)
            np.testing.assert_allclose(u[i[j]].sum(0), 0, atol=1e-11)
    return mask, port, u, quadratic


def run():
    x, y, g, ids = sc.cv.b.load_manifest()
    f, final, _, hashes = sc.inputs(y, g, ids)
    reg = x.Deck.notna().to_numpy()
    fixed, _ = rn.recover(x, ids)
    in_use, port, u, z = design(fixed, g, reg)
    raw, side, v, _ = design(x, g, reg)
    sc.cv.equal(raw, in_use)
    sc.cv.equal(side, port)
    n = len(y)
    features = [
        u[:, :2],
        u[:, :1],
        np.c_[u[:, :2] * port[:, None], u[:, :2] * (~port[:, None])],
        u,
        v[:, :2],
        z[:, None],
    ]
    visible = [np.broadcast_to(a[:n], (3, n, a.shape[1])) for a in features]
    sc.cv.equal([in_use[:n].sum(), np.any(u[:n] != 0, axis=1).sum()], [651, 461])
    parts = []
    detail = {}
    for count in (6, 12):
        pair, detail[count] = sc.predict(y, g, f, final, visible, count)
        base, out = pair
        sc.cv.equal((out[:, ~in_use[:n]] >= 0.5), (np.tile(base, (len(NAMES), 1))[:, ~in_use[:n]] >= 0.5))
        parts.append(pair)
    stats, ok = ct.summarize(y, g, final, parts, x[FEES].fillna(0).sum(axis=1).to_numpy(float)[:n] > 0, NAMES)
    coverage = {}
    for key, a in (("train", slice(0, n)), ("test", slice(n, None))):
        coverage[key] = dict(
            eligible=int(in_use[a].sum()),
            nonzero=int(np.any(u[a] != 0, axis=1).sum()),
            port=int(port[a].sum()),
        )
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        coverage=coverage,
        calibration=detail,
        stats=stats,
        advance=ok,
        limits="The current immediate cabin rule was developed on these labels. Population, length, and coverage were inspected before this conditional test.",
    )
    (sc.cv.REPORT / "cabin_runs.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
