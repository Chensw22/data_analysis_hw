"""Is the shift in Mars party layouts relevant to prediction on the visible roster?"""

import json
import numpy as np
from scipy.stats import hypergeom
from threadpoolctl import threadpool_limits

from experiments.local_d15 import stage_calibration as sc
from experiments.local_d15.stage_calibration import cv

NAMES = ("shared", "by_deck", "gap")


def layout(x, g, n):
    size = np.bincount(g)[g]
    cv.equal(x.BookingSize, size)
    assert x.HomePlanet.groupby(g).nunique().max() == 1
    home = x.HomePlanet.groupby(g).transform("first")
    known = x.Deck.groupby(g).transform("count").to_numpy() == size
    mars = home.eq("Mars").fillna(False).to_numpy(bool)
    fees = x[["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]].to_numpy(float)
    paid = np.nansum(fees, axis=1) > 0
    party = mars & known & (size > 1) & (np.bincount(g, weights=paid)[g] > 0)
    rows = party & paid
    deck = x.Deck.map(dict(D=0, E=1, F=2)).fillna(-1).to_numpy(int)
    assert min(deck[party]) >= 0
    mixed = x.Deck.groupby(g).transform("nunique").to_numpy() > 1
    stratum = np.minimum(size, 4)
    orders = np.flatnonzero(party & np.r_[True, g[1:] != g[:-1]])
    assert len(orders) == len(set(g[party]))
    # Conditional on the number of test orders of each party size, the mixed count is hypergeometric.
    table = {}
    pmf = np.ones(1)
    expected = 0.0
    for j in (2, 3, 4):
        u = orders[stratum[orders] == j]
        total = len(u)
        successes = int(mixed[u].sum())
        draws = int((u >= n).sum())
        observed = int(mixed[u[u >= n]].sum())
        v = hypergeom.pmf(np.arange(draws + 1), total, successes, draws)
        pmf = np.convolve(pmf, v)
        expected += successes * draws / total
        table[str(j)] = dict(train=[successes - observed, total - draws], test=[observed, draws])
    assert abs(pmf.sum() - 1) < 1e-10
    n_test = int(mixed[orders[orders >= n]].sum())
    cv.equal([len(orders), int(mixed[orders].sum()), int((orders >= n).sum()), n_test], [421, 193, 148, 80])
    info = dict(
        orders=table,
        expected_mixed=expected,
        observed_mixed=n_test,
        upper_tail=float(pmf[n_test:].sum()),
        two_sided=float(pmf[np.abs(np.arange(len(pmf)) - expected) >= abs(n_test - expected) - 1e-10].sum()),
    )

    def center(a):
        group = (stratum * 3 + deck)[rows]
        mean = np.bincount(group, weights=a[rows]) / np.bincount(group).clip(1)
        z = np.zeros(len(g))
        z[rows] = a[rows] - mean[group]
        np.testing.assert_allclose(np.bincount(group, weights=z[rows]), 0, atol=1e-10)
        return z

    u = center(mixed)
    gap = center((np.bincount(g, weights=deck)[g] - deck) / (size - 1).clip(1) - deck)
    designs = [u[:, None], u[:, None] * (deck[:, None] == np.arange(3)), gap[:, None]]
    # No outcomes or train/test indicators are used in the covariates.
    return (
        np.where(rows, 2 * deck + mixed.astype(int), -1),
        [np.broadcast_to(a[:n], (3, n, a.shape[1])) for a in designs],
        info,
    )


def run():
    x, y, g, ids = cv.b.load_manifest()
    n = len(y)
    assert "Transported" not in x and not np.intersect1d(g[:n], g[n:]).size
    cells, designs, info = layout(x, g, n)
    fold, final, _, _ = sc.inputs(y, g, ids)
    base = final[1:]
    train, test = (np.bincount(j[j >= 0], minlength=6) for j in (cells[:n], cells[n:]))
    assert train.min() > 0
    right = (base >= 0.5) == y
    acc = np.stack([right[:, cells[:n] == j].mean(1) for j in range(6)], axis=1)
    info.update(
        train_payers=train.tolist(),
        test_payers=test.tolist(),
        baseline=acc.tolist(),
        development=(acc @ (train / train.sum())).tolist(),
        standardized=(acc @ (test / test.sum())).tolist(),
    )
    print("Layout", info, flush=True)
    pairs, details = zip(*(sc.predict(y, g, fold, final, designs, k) for k in (6, 12)), strict=True)
    stats, ok = cv.up.sleep_propensity.assess(y, g, pairs, NAMES)
    for j, name in enumerate(NAMES):
        step = np.stack([arms[j] for _, arms in pairs])
        cv.equal(step[:, cells[:n] < 0] >= 0.5, base[:, cells[:n] < 0] >= 0.5)
        delta = ((step >= 0.5) == y).astype(int) - right
        r = stats[name]
        r["net_by_size"] = delta.sum(1).tolist()
        r["by_cell"] = [delta[:, cells[:n] == k].sum(1).tolist() for k in range(6)]
        cv.equal(delta.sum(1), np.subtract(r["fixed"], r["harmed"]))
    report = dict(
        protocol="1ca2d306",
        cell_order=["D", "D_mixed", "E", "E_mixed", "F", "F_mixed"],
        splits=[6, 12],
        layout=info,
        results=stats,
        coefficients=[[a["weights"][0] for a in v] for v in details],
        retain=bool(ok and min(stats["shared"]["net_by_size"]) > 0),
        limits="Exploratory subgroup chosen after roster screening. The conditional tail probability does not account for that selection. Standardization assumes constant development accuracy per cell and is restricted to eligible payers. The bootstrap keeps whole bookings, averaging over both partition schemes.",
    )
    (cv.REPORT / "mars_parties.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
