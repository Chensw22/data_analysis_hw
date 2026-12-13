"""Keep each Earth retail budget fixed, resample the FoodCourt fraction.

Donor fractions come from other orders with similar observed spending and
demographics. No outcomes inform the donors. Compare preserving the pattern
of zero charges against allowing changes in the set of services visited.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from experiments.bills_d14.run import table, model, prediction
from experiments.exposure_d14.run import run
from experiments.lightpfn_d02.run import load_manifest
from experiments.local_d14.evaluate import ART, odds, compare


def encode(ids, g):
    f, _, orders, check = load_manifest()
    np.testing.assert_array_equal(ids, check)
    np.testing.assert_array_equal(g, orders)
    x = table(ids)
    amount = x[:, 1] + x[:, 2]
    scope = f.HomePlanet.eq("Earth").fillna(False).to_numpy(bool) & (amount > 0)
    r = np.flatnonzero(scope)
    share = x[r, 1] / amount[r]
    active = (x[r, 1] > 0).astype(int) + 2 * (x[r, 2] > 0)
    other = np.nan_to_num(x[:, [0, 3, 4]])
    design = np.c_[
        np.log1p(amount),
        0.45 * np.log1p(other.sum(1)),
        0.28 * np.log1p(other),
        f.Age.fillna(26).to_numpy() / 35,
        0.3 * np.log(f.BookingSize.to_numpy()),
        0.4 * pd.get_dummies(f[["Deck", "Side", "Destination"]], dummy_na=True, dtype=float).to_numpy(),
    ][r]
    probes = {k: np.zeros((len(ids), 5)) for k in ("unrestricted", "visits")}
    for a in np.array_split(np.arange(len(r)), 24):
        dist = cdist(np.nan_to_num(design[a]), np.nan_to_num(design), "sqeuclidean")
        dist[g[r[a], None] == g[r]] = np.inf
        for key in probes:
            if key == "visits":
                dist[active[a, None] != active] = np.inf
            near = np.argpartition(dist, 48, axis=1)[:, :48]
            assert np.isfinite(np.take_along_axis(dist, near, axis=1)).all()
            probes[key][r[a]] = np.quantile(share[near], [0.1, 0.3, 0.5, 0.7, 0.9], axis=1).T
    return (x, amount, probes), scope


def corrections(design, scope, y, t, q, p):
    x, amount, probes = design
    base = model(x[t], y[t], 1401)
    train = t[scope[t]]
    where = scope[q]
    query = q[where]
    initial = prediction(base, x[query])
    result = {}
    for name, shares in probes.items():

        def assign(rows, indices):
            z = np.tile(x[rows], (len(indices), 1))
            total = np.tile(amount[rows], len(indices))
            z[:, 1] = np.rint(total * shares[rows][:, indices].T.ravel())
            if name == "visits":
                both = np.tile((x[rows, 1] > 0) & (x[rows, 2] > 0), len(indices))
                z[both, 1] = np.clip(z[both, 1], 1, total[both] - 1)
            z[:, 2] = total - z[:, 1]
            np.testing.assert_array_equal(z[:, 1] + z[:, 2], total)
            if name == "visits":
                np.testing.assert_array_equal(z[:, 1:3] > 0, np.tile(x[rows, 1:3] > 0, (len(indices), 1)))
            return z

        samples = assign(query, range(5))
        augmented = model(np.r_[x[t], assign(train, [1, 3])], np.r_[y[t], np.tile(y[train], 2)], 1401)
        raw = prediction(base, samples).reshape(5, -1).mean(0) - initial
        learned = prediction(augmented, samples).reshape(5, -1).mean(0) - initial
        agreed = np.where(raw * learned > 0, np.sign(raw) * np.minimum(abs(raw), abs(learned)), 0.0)
        for key, values in dict(direct=raw, trained=learned, agreed=agreed).items():
            v = np.zeros(len(q))
            v[where] = 0.6 * values
            result[name + "_" + key] = v
    return result


def check_replacement():
    # Downstream screen. Test the same seven decisions using a different
    # retail estimate, while leaving the single-omission correction in place.
    with np.load(ART / "local_d14/reference.npz") as z:
        base, ids, y = z["primary"], z["ids"], z["y"]
    n = len(y)
    parent = pd.read_csv(ART / "local_d14/shortlist/01_bills.csv")
    np.testing.assert_array_equal(parent.PassengerId, ids[n:])
    with (
        np.load(ART / "allocation_d14/unrestricted_direct.npz") as a,
        np.load(ART / "bills_d14/censor_pay.npz") as b,
    ):
        for packet in (a, b):
            np.testing.assert_array_equal(packet["ids"], ids[n:])
        changes = a["fold"] + b["fold"]
        print("replacement", compare(y, base, changes, np.flatnonzero(np.isfinite(base[:n]))))
        labels = odds(base[n:]) + a["delta"] + b["delta"] >= 0
        np.testing.assert_array_equal(labels, parent.Transported)
        print("Reproduced all", len(labels), "decisions of 01")


if __name__ == "__main__":
    with threadpool_limits(1):
        run(encode, corrections, ART / "allocation_d14")
        check_replacement()
