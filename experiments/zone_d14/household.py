"""Conditional effects of other travellers in the Earth G-deck field.

Retain the party scope, spatial prior and quadrature of 05. Test whether
observed activities tell us how much of the shared shock reaches each
traveller. Compare exact cabin and booking as the unit of dependence.
"""

import json
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.zone_d14.run import ROOT, OUT, FEES, data, graph, get_rows, odds, score
from experiments.zone_d14.random_effect import integrated
from experiments.local_d14.evaluate import ART, compare


def profile(ids, g, eligible):
    frame = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{k}.csv", usecols=lambda c: c != "Transported")
            for k in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(frame.PassengerId, ids)

    # Never merge unrelated bookings when the location or name is missing.
    def code(values):
        return pd.factorize(pd.Series(g.astype(str)) + "_" + values.fillna("?"))[0]

    cabin = code(frame.Cabin.fillna(frame.Cabin.groupby(g).transform("first")))
    kin = code(frame.Name.str.split().str[-1])
    age = frame.Age.fillna(27).to_numpy()
    asleep = frame.CryoSleep.map({True: 1.0, False: 0.0}).fillna(0.5).to_numpy()
    cost = frame[FEES].fillna(0).to_numpy()
    paid = cost.sum(1)
    count = np.bincount(g)[g]
    traits = np.c_[
        age / 35.0,
        age < 13,
        age > 40,
        asleep,
        paid > 0,
        np.log1p(paid) / 7.0,
        np.log1p(cost) / 7.0,
        cost / (paid[:, None] + 1),
    ]

    def peers(index):
        total = pd.DataFrame(traits).groupby(index).transform("sum").to_numpy()
        others = np.bincount(index)[index] - 1
        return (total - traits) / np.maximum(1.0, others[:, None]), others

    all_peers, _ = peers(g)
    same_kin, relatives = peers(kin)
    same_cabin, roommates = peers(cabin)
    profile = np.c_[
        relatives / count,
        roommates / count,
        all_peers,
        0.7 * (same_kin - all_peers),
        0.7 * (same_cabin - all_peers),
    ]
    # The interacted columns distinguish an awake child from a sleeping adult.
    features = np.c_[
        0.24 * profile, 0.18 * profile * (age < 13)[:, None], 0.23 * profile * (asleep - 0.5)[:, None]
    ]
    return cabin, features * eligible[:, None], np.where(eligible, 1.0, 0.75 / (1.0 + paid / 900))


def models(ids, g):
    fields, eligible, gates = graph(ids, g, 0.5)
    (x, prior), pop = fields["shared_field"]
    cabin, peer, load = profile(ids, g, eligible)
    richer = sparse.hstack([x, peer], format="csr")
    ridge = sparse.block_diag([prior, sparse.eye(peer.shape[1])], format="csc")
    return (
        gates["party"],
        pop,
        dict(
            context=(richer, ridge, g, eligible),
            cabin=(x, prior, cabin, eligible),
            attenuated=(x, prior, g, load),
            combined=(richer, ridge, cabin, load),
        ),
    )


def predict(y, g, setup, t, q, reference):
    mask, pop, arms = setup
    assert not np.intersect1d(g[t], g[q]).size
    a, b = t[pop[t]], q[mask[q]]
    for label, (x, prior, index, scale) in arms.items():
        assert (scale[b] == 1).all()
        logits = integrated(x, prior, index, a, b, y, scale, False)
        delta = np.zeros(len(q))
        delta[mask[q]] = 0.75 * (logits - odds(reference[b]))
        yield label, delta


def run():
    s = data()
    ids, g, y, _, bases, views = s
    n = len(y)
    m = models(ids, g)
    changes = {k: {p: np.full(len(g), np.nan) for p in bases} for k in m[2]}
    for tag in views:
        t, q = get_rows(tag)
        name = "alt" if tag.startswith("alt") else "fold"
        for k, d in predict(y, g, m, t, q, bases[name]):
            changes[k][name][q] = d
        print(tag, flush=True)
    with np.load(OUT / "joint_party.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids[n:])
        old = dict(fold=np.r_[z["fold"], z["delta"]], alt=np.r_[z["alt"], np.full(len(ids) - n, np.nan)])
    control, baseline = score(s, old)
    report = dict(control=control)
    retain = []
    for k, d in changes.items():
        r, edited = score(s, d)
        r["changed_vs_zone"] = int((edited != baseline).sum())
        for p, base in bases.items():
            np.testing.assert_array_equal(np.isfinite(d[p]), np.isfinite(old[p]))
            q = np.flatnonzero(np.isfinite(d[p][:n]))
            r["vs_zone_" + p] = compare(y, expit(odds(base) + old[p]), d[p] - old[p], q)
        if r["changed_vs_zone"] and all(
            r[p][0] > r[p][1] and r[p][2] > 0 and r["vs_zone_" + p]["net"] >= 0 for p in bases
        ):
            retain.append(k)
        report[k] = r
        print(k, r, flush=True)
    if retain:
        remaining = m[2].copy()
        m = (m[0], m[1], {k: remaining[k] for k in retain})
        refs = np.full(n, np.nan)
        for k in retain:
            changes[k]["fresh"] = np.full(n, np.nan)
        for i in range(4):
            with np.load(ART / f"replication_d14/fold{i}.npz") as z:
                q, t = z["q"], z["t"]
                np.testing.assert_array_equal(z["ids"], ids[q])
                assert np.isnan(refs[q]).all()
                refs[q] = expit(odds(z["pred"]).mean(0))
            for k, d in predict(y, g, m, t, q, refs):
                changes[k]["fresh"][q] = d
        for k in retain:
            a = changes[k]
            assert np.isfinite(a["fresh"]).all()
            r = compare(y, refs, a["fresh"], np.arange(n))
            report[k]["fresh"] = r
            print(k, r, flush=True)
            if r["net"] >= 15 and r["log_gain"] > 0:
                np.savez_compressed(
                    OUT / f"household_{k}.npz",
                    ids=ids[n:],
                    delta=a["fold"][n:],
                    fold=a["fold"][:n],
                    alt=a["alt"][:n],
                    fresh=a["fresh"],
                )
    (OUT / "household.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
