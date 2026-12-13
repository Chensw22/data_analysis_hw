"""Exploratory peak search on the replay residuals.

Scan all discrete frequencies after zero padding, excluding broad trends.
Compare the largest peak anywhere in the scan to the same maximum with
a common random sign per booking. A diagnostic reference, not a formal
significance test on these reused and adaptively selected predictions.
"""

import numpy as np
from scipy.fft import rfft, next_fast_len
from experiments.lightpfn_d02.run import load_manifest
from experiments.zone_d14.run import FEES
from experiments.local_d14.evaluate import ART


def peaks(position, residual, group, flips):
    size = next_fast_len(2 * (position.max() + 1), real=True)
    norm = np.linalg.norm(np.bincount(group, weights=residual))
    scores = []
    for b in range(0, len(flips), 32):
        weights = flips[b : b + 32, group] * residual
        blocks = np.array([np.bincount(position, weights=w, minlength=size) for w in weights])
        power = np.abs(rfft(blocks)) ** 2 / norm**2
        power[:, :10] = 0
        scores.extend(power.max(1))
    return np.array(scores)


def scan():
    x, y, g, ids = load_manifest()
    n = len(y)
    with np.load(ART / "local_d14/reference.npz") as z:
        for k, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[k], v)
        p = z["primary"][:n]
    paid = x[FEES].gt(0).any(axis=1).to_numpy()
    deck = x.Deck.fillna("?").to_numpy()
    side = x.Side.fillna("?").to_numpy()
    earth = x.HomePlanet.eq("Earth").fillna(False).to_numpy()
    solo = np.bincount(g)[g] == 1
    zero = (deck == "G") & earth & ~paid
    scopes = {
        "all": np.ones(len(g), bool),
        "G0": zero,
        "GP0": zero & (side == "P"),
        "GS0": zero & (side == "S"),
        "Gsolo": zero & solo,
        "Group": zero & ~solo,
        "F+": (deck == "F") & paid,
        "G+": (deck == "G") & paid,
        "paid": paid,
    }
    order = np.argsort(ids)
    person = np.argsort(order)
    coords = {"cabin": x.CabinNumber.fillna(-1).to_numpy(int), "book": g, "person": person}
    rng = np.random.default_rng(141331)
    flips = rng.integers(0, 2, size=(1024, g.max() + 1), dtype=np.int8) * 2 - 1
    flips[0] = 1
    top = np.zeros(len(flips))
    for subset, mask in scopes.items():
        best = {}
        for name, t in dict(coords, within=np.cumsum(mask[order])[person]).items():
            q = np.flatnonzero(mask[:n] & np.isfinite(p) & (t[:n] >= 0))
            residual = y[q] - p[q]
            score = peaks(t[q], residual - residual.mean(), g[q], flips)
            top = np.maximum(top, score)
            best[name] = round(float(score[0]), 3)
        print(subset, best)
    print(
        "observed max",
        top[0],
        "shuffled median, 95th percentile",
        np.quantile(top[1:], [0.5, 0.95]),
        "at least as large",
        sum(top[1:] >= top[0]),
        "of",
        len(top) - 1,
    )


if __name__ == "__main__":
    scan()
