"""Calibrate F-deck paid passenger probabilities with doubly held-out orders."""

import json
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import adjacent_covariance as ac, cabin_transfer as ct, restored_neighbors as rn
from experiments.local_d15.inner_size import paired
from experiments.local_d15.stage_calibration import cv
from experiments.local_d15 import stage_calibration as sc

PROTOCOL = "d5abc7fe"
NAMES = ("joint", "pooled", "origin", "side", "additive", "slope", "restored")
GROUPS = ("earth_port", "earth_starboard", "mars_port", "mars_starboard")


def membership(x, g):
    assert "Transported" not in x
    cell = cv.at.profiles(x, g)[0]
    flag = x.Deck.eq("F").fillna(False).to_numpy(bool)
    sides = x.Side.fillna("?").to_numpy()
    return np.column_stack([flag & (sides == s) & (cell == c) for c in (0, 2) for s in ("P", "S")]).astype(
        float
    )


def designs(d, more, final):
    n = final.shape[1]
    full = np.broadcast_to(d[:n], (3, n, 4))
    origin, side = (full.reshape(3, n, 2, 2).sum(axis) for axis in (-1, -2))
    common = origin.sum(2, keepdims=True)
    return [
        full,
        common,
        origin,
        side,
        np.concatenate([origin, side], axis=2),
        np.concatenate([full, full * (2 * final - 1)[:, :, None]], axis=2),
        np.broadcast_to(more[:n], full.shape),
    ]


def verify(y, f, final, d, m, estimate):
    updated = final[1 if m == 6 else 2].copy()
    for k in range(m):
        leave = (f % m) == k
        odds = logit(np.where(f % 6 == k % 6, final[1], final[0]))
        for col in d.T:
            learn = ~leave & (f % 3 == k % 3) & (col > 0)
            check = leave & (col > 0)

            def equation(b):
                return sc.PENALTY * b + np.sum(expit(odds[learn] + b) - y[learn])

            delta = brentq(equation, -10, 10)
            updated[check] = expit(logit(updated[check]) + delta)
    cv.equal(updated >= 0.5, estimate >= 0.5)
    drift = float(np.max(abs(updated - estimate)))
    assert drift < 2.0e-6
    return drift


def run():
    x, y, g, ids = cv.b.load_manifest()
    n = len(y)
    f, final, _, sources = sc.inputs(y, g, ids)
    w, fill = rn.recover(x, ids)
    d, more = membership(x, g), membership(w, g)
    cv.equal(d[~fill], more[~fill])
    assert np.all(d <= more)
    mats = designs(d, more, final)
    parts = []
    cells = {}
    drift = {}
    for m in (6, 12):
        (ref, out), _ = sc.predict(y, g, f, final, mats, m)
        drift[m] = verify(y, f, final, d[:n], m, out[0])
        row = {}
        for name, col in zip(GROUPS, d.T, strict=True):
            i = np.flatnonzero(col[:n])
            a = paired(y, i, ref, out[0])
            a.update(
                n=len(i),
                roster=int(col[n:].sum()),
                actual=int(y[i].sum()),
                expected=round(float(ref[i].sum()), 4),
                updated=round(float(out[0, i].sum()), 4),
            )
            row[name] = a
        cells[m] = row
        print(m, row, flush=True)
        parts.append((ref, out))
    assert sc.PENALTY == 16
    stats, ok = ct.summarize(y, g, final, parts, cv.at.profiles(x, g)[0][:n] < 4, NAMES)
    support = ac.unanimous(y, g, ids, f, parts, NAMES)
    report = dict(
        protocol=PROTOCOL,
        sources=sources,
        solver_drift=drift,
        groups=cells,
        stats=stats,
        extra_per_group=(more - d).sum(0).astype(int).tolist(),
        consensus=support,
        advance=bool(ok),
        limits="Exploratory follow-up to aggregate residuals. Sixth and twelfth splits reuse the same orders.",
    )
    (cv.REPORT / "origin_side.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
