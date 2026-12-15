"""Estimate the contribution of nearby manifest records across nested passenger groups."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import booking_covariance as bc, restored_neighbors as rn, scale_mix as sm
from experiments.local_d15.booking_covariance import cv, sc, ct

PROTOCOL = "63e6c10e"
NAMES = ("all", "without_side", "fixed", "reverse")
TERMS = ("deck", "paid", "side", "solo")


def features(x, g, ids):
    assert "Transported" not in x
    fixed, recovered = rn.recover(x, ids)
    size = np.bincount(g)[g]
    solo = size == 1
    bill = x[bc.lin.FEES].fillna(0).to_numpy(float)
    amount = bill.sum(1)
    paid = amount > 0
    age = x.Age.to_numpy(float)
    dest = x.Destination.fillna("?").to_numpy()
    fields = np.column_stack(
        (
            solo,
            solo & ~paid,
            solo & paid,
            ~solo & ~paid,
            ~solo & paid,
            x.CryoSleep.eq("True").fillna(False).to_numpy(bool),
            age < 14,
            age >= 30,
            age >= 50,
            dest == "TRAPPIST-1e",
            dest == "55 Cancri e",
            size == 2,
            size >= 4,
            bill > 0,
            np.log1p(amount),
            bill[:, 1:3].sum(1) > 0,
        )
    ).astype(float)
    assert fields.shape == (len(g), 20)
    number = fixed.CabinNumber.fillna(-1).to_numpy(int)
    side = fixed.Side.fillna("?").to_numpy()
    deck = fixed.Deck.fillna("?").to_numpy()
    active = x.Deck.isin(list("ABCDEFG")).to_numpy(bool)
    D = np.zeros((len(g), 21))
    edges = np.zeros(len(g), int)
    for level in "ABCDEFG":
        for lane in "PS":
            rows = np.flatnonzero((deck == level) & (side == lane))
            pos = number[rows]
            assert (pos >= 0).all()
            occupancy = np.bincount(pos)
            slot = np.full(len(occupancy), -1)
            slot[pos] = g[rows]
            cv.equal(slot[pos], g[rows])
            avg = np.zeros((len(slot), fields.shape[1]))
            np.add.at(avg, pos, fields[rows] / occupancy[pos, None])
            avg -= avg[occupancy > 0].mean(0)
            # Each adjacent pair contributes once to each of its two cabins.
            left = np.flatnonzero((occupancy[1:] > 0) & (occupancy[:-1] > 0))
            right = left + 1
            gaps = slot[right] - slot[left]
            assert gaps.min() > 0
            gap = np.log1p(gaps)
            gap -= gap.mean()
            nearby = np.zeros((len(slot), D.shape[1]))
            for target, source in ((left, right), (right, left)):
                nearby[target, :-1] += avg[source]
                nearby[target, -1] += gap
            D[rows] = nearby[pos]
            edges[rows] = np.bincount(np.r_[left, right], minlength=len(slot))[pos]
    D[~active] = 0
    D /= np.sqrt(np.mean(D[active] ** 2, axis=0) * D.shape[1])
    assert np.isfinite(D).all() and not D[recovered].any()
    return D, (deck, paid, side, solo), active, edges


def unanimous(y, g, ids, f, parts, names):
    with np.load(sc.tw.OUT / "replay.npz") as z:
        votes = np.vstack(list(sm.vote_groups(z, y, g, ids, f).values()))
    digest = json.loads((cv.REPORT / "other_missing.json").read_text())["sha256"]
    path = sc.tw.OUT.parent / "b20f7d3c" / "combined.npz"
    assert cv.b.sha256(path) == digest
    with np.load(path) as z:
        cv.equal(z["ids"], ids[: len(y)])
        votes = np.vstack((votes, z["combined"]))
    hit = (votes >= 0.5) == y
    miss = ~(np.isfinite(votes) & hit).any(0)
    good = ~(np.isfinite(votes) & ~hit).any(0)
    cv.equal([len(votes), miss.sum()], [27, 663])
    ans = {}
    for j, name in enumerate(names):
        outcome = np.stack([(p[j] >= 0.5) == y for _, p in parts])
        ans[name] = dict(
            repaired=outcome[:, miss].sum(1).tolist(), broken=(~outcome[:, good]).sum(1).tolist()
        )
    return ans


def kernels(X, groups):
    layers = np.empty((len(TERMS), len(X), len(X)), np.float32)
    matrix = (X @ X.T).astype(np.float32)
    # The third kernel is omitted by the shared no-interaction control.
    for a in (0, 1, 3, 2):
        field = groups[a]
        matrix *= field[:, None] == field
        layers[a] = matrix
    return layers


def run():
    x, y, g, ids = cv.b.load_manifest()
    n = len(y)
    f, final, _, hashes = sc.inputs(y, g, ids)
    D, groups, active, edges = features(x, g, ids)
    pred = np.full((2, len(NAMES), n), np.nan)
    weights = {6: [], 12: []}
    for j in range(3):
        i = np.flatnonzero(f % 3 == j)
        assert not np.intersect1d(g[i], g[:n][f % 3 != j]).size
        K = kernels(D[i], tuple(col[i] for col in groups))
        for u, m in enumerate((6, 12)):
            for k in range(j, m, 3):
                t, q = np.flatnonzero(f[i] % m != k), np.flatnonzero(f[i] % m == k)
                cv.equal(i[q], np.flatnonzero(f % m == k))
                assert not np.intersect1d(g[i[t]], g[i[q]]).size
                delta, b = bc.solve(K, t, q, g[i], final[0, i], y[i[t]])
                ref = final[u + 1, i[q]]
                pred[u][:, i[q]] = np.where(delta == 0, ref, expit(logit(ref) + delta))
                weights[m].append(dict(fold=k, coefficients=b.round(7).tolist()))
        del K
        print(j, "done", flush=True)
    assert ((pred > 0) & (pred < 1)).all()
    parts = list(zip(final[1:], pred, strict=True))
    for old, p in parts:
        masked = ~active[:n] | (edges[:n] == 0)
        cv.equal(p[:, masked], np.tile(old[masked], (len(p), 1)))
    stats, ok = ct.summarize(y, g, final, parts, groups[1][:n], NAMES)
    votes = unanimous(y, g, ids, f, parts, NAMES)
    top = votes[NAMES[0]]
    keep = ok and min(np.subtract(top["repaired"], top["broken"])) > 0
    coverage = {
        name: np.bincount(edges[span][active[span]], minlength=3).tolist()
        for name, span in (("train", slice(0, n)), ("test", slice(n, None)))
    }
    result = dict(
        protocol=PROTOCOL,
        sources=hashes,
        neighbor_counts=coverage,
        terms=TERMS,
        weights=weights,
        metrics=stats,
        consensus=votes,
        advance=bool(keep),
        limits="Several univariate associations on the same development set motivated these views. No held labels enter the neighbor design or calibration. The 27-way consensus is used only for evaluation.",
    )
    (cv.REPORT / "adjacent_covariance.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(coverage, top, keep)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
