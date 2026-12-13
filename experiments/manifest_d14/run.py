"""Explore booking roles, family contrasts and cross-booking surname residuals.

Rows from a query booking receive no labels from that booking. Teacher risks are
from the archived CatBoost booking-held fits. All evaluation sets have been used
for development. Only distinct candidates beating two proxies are retained.
"""

from pathlib import Path
import sys
import hashlib
import json

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.challenge_d13.readout import setup, stats
from experiments.receipt_index_directions_d05.run import get_rows, teacher, FEES
from experiments.support_d13.run import fit
from scored_neighborhood_incumbent import load, odds

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/manifest_d14"


def relations(ids, g):
    tab = pd.concat(
        [
            pd.read_csv(
                ROOT / f"data/official/{part}.csv",
                usecols=[
                    "PassengerId",
                    "Name",
                    "HomePlanet",
                    "Cabin",
                    "Destination",
                    "Age",
                    "CryoSleep",
                    *FEES,
                ],
            )
            for part in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(tab.PassengerId, ids)
    # Directed links with all members of the same booking. Names are compared
    # only for an exact last-name match, never assumed to imply kinship.
    n = len(ids)
    size = np.bincount(g)[g]
    ages = tab.Age.fillna(28).to_numpy()
    surname = tab.Name.str.split().str[-1].fillna("?").to_numpy()
    home = tab.HomePlanet.fillna("?").to_numpy()
    cabin = tab.Cabin.fillna("?").to_numpy()
    route = tab.Destination.fillna("?").to_numpy()
    payer = (tab[FEES].sum(axis=1) > 0).to_numpy()
    sleeper = tab.CryoSleep.map({True: 1.0, False: 0.0}).fillna(0.5).to_numpy()
    child = ages < 13
    yadult = (ages >= 13) & (ages < 23)

    def edges(key):
        k = pd.factorize(key)[0]
        mat = sparse.csr_matrix((np.ones(n), (np.arange(n), k)))
        return (mat @ mat.T).nonzero()

    u, v = edges(g)
    i, j = u[u != v], v[u != v]

    def same(a, i, j):
        return ((a[i] == a[j]) & (a[i] != "?")).astype(float)

    def pool(a):
        return np.bincount(i, weights=a, minlength=n) / np.maximum(1, size - 1)

    gap = ages[j] - ages[i]
    shared = same(surname, i, j)
    older = np.exp(-0.5 * ((gap - 28) / 10.0) ** 2) * shared
    younger = np.exp(-0.5 * ((gap + 28) / 10.0) ** 2) * shared
    similar = np.exp(-0.5 * (gap / 8.0) ** 2)
    kin = np.c_[
        pool(older),
        pool(younger),
        pool(similar * shared),
        pool(similar * (1.0 - shared)),
        pool(same(cabin, i, j)),
        pool(same(route, i, j)),
        pool(shared),
    ]
    composition = np.c_[
        pool(child[j]),
        pool(yadult[j]),
        pool(ages[j] >= 45),
        pool(sleeper[j]),
        pool(payer[j]),
        pool(sleeper[j] * (sleeper[i] - 0.5)),
        pool(payer[j] * (payer[i] - 0.5)),
        np.log(size),
    ]
    # Paying companions. Compare the personal service mix relative to
    # that of other paying members. Without a payer peer this block is zero.
    bill = tab[FEES].fillna(0.0).to_numpy()
    favorable = (bill[:, 1] + bill[:, 2]) / (1.0 + bill.sum(1))
    amount = np.log1p(bill.sum(1))
    paid_pair = payer[i] & payer[j]
    mix = (favorable[i] - favorable[j]) * paid_pair
    wealth = (amount[i] - amount[j]) * paid_pair
    bill_context = np.c_[
        pool(mix),
        pool(wealth),
        pool(abs(mix)),
        pool(mix * shared),
        pool(mix * similar),
        pool(paid_pair * (gap > 15)),
        pool(paid_pair * (gap < -15)),
    ]
    # Is the payer accompanied by a younger child, a nonpaying adult or
    # a peer with a different itinerary? Treat missing fields as unknown.
    escort = np.c_[
        pool(child[j] * shared),
        pool(child[j] * (1.0 - shared)),
        pool((1.0 - payer[j]) * (~child[j])),
        pool(sleeper[j] * shared),
        pool(sleeper[j] * (1.0 - shared)),
        pool(older - younger),
        pool((1.0 - same(route, i, j)) * (route[i] != "?") * (route[j] != "?")),
    ]
    u, v = edges(surname)
    good = (g[u] != g[v]) & (surname[u] != "?") & (home[u] == home[v])
    a, b = u[good], v[good]
    same_age = np.exp(-abs(ages[a] - ages[b]) / 16)
    same_role = (child[a] == child[b]) & (payer[a] == payer[b])
    reg = (
        0.25 + same(route, a, b) + same_age + same_role + same(tab.Cabin.str[0].fillna("?").to_numpy(), a, b)
    )
    other = sparse.csr_matrix((reg / size[b], (a, b)), shape=(n, n))
    return kin, composition, (i, j, pool, older, younger, similar, shared), other, bill_context, escort


def design(tag, s, rels):
    ids, g, y, _, _, views, _, _ = s
    t, q = get_rows(tag)
    np.testing.assert_array_equal(q, views[tag][0])
    assert not np.intersect1d(g[t], g[q]).size
    kin, composition, (i, j, pool, older, younger, similar, shared), other, bill_context, escort = rels
    p = np.full(len(ids), 0.5)
    p[np.r_[t, q]] = teacher(tag, ids, t, q)[0]
    p0 = p - 0.5
    # Unlabelled companion contrasts: evidence relative to self at three
    # approximate generation gaps, plus same-surname vs other companions.
    diff = p[j] - p[i]
    signed = np.c_[
        pool(diff),
        pool(p0[j]),
        pool(abs(diff)),
        pool(diff * older),
        pool(diff * younger),
        pool(diff * similar),
        pool(diff * shared),
        pool(p0[j] * (1.0 - shared)),
    ]
    roles = np.c_[kin, kin * p0[:, None]]
    party = np.c_[composition, composition * p0[:, None]]
    # Cross-booking residuals can use training orders only. Teacher values for
    # donors were held out by booking inside the corresponding training split.
    h = other[q][:, t]
    mass = np.asarray(h.sum(1)).ravel() + 4.0
    residual = y[t] - p[t]
    peer = (h @ np.c_[residual, residual * p0[t], p0[t]]) / mass[:, None]
    names = np.c_[peer, p0[q, None] * peer]
    # Contrast same-age companions with possible intergenerational pairs.
    hierarchy = np.c_[
        pool(diff * older),
        pool(diff * younger),
        pool(abs(diff) * similar),
        pool(p0[j] * (older - younger)),
        pool((p0[i] + p0[j]) * shared),
    ]
    return q, dict(
        roles=roles[q],
        party=party[q],
        signed=signed[q],
        names=names,
        within=np.c_[roles[q], party[q], signed[q]],
        spend=bill_context[q],
        escort=np.c_[escort, escort * p0[:, None]][q],
        hierarchy=hierarchy[q],
    )


def estimate(parts, key, w, s, seed=None, leave_gate=None):
    ids, g, y, _, _, views, anchors, _ = s
    # Alternate assignments are diagnostics of split sensitivity; every
    # assignment yields the very same pooled test model.
    four = g % 4 if seed is None else np.random.default_rng(seed).integers(0, 4, size=g.max() + 1)[g]

    def predict(x, p, y, target):
        z = np.maximum(x.std(axis=0), 0.05)
        b = fit(x / z, p, y, len(y) * 0.08, w)
        return (target / z) @ b

    shifts = {}
    for pref, (prior, _, known) in anchors.items():
        delta = np.full(len(ids), np.nan)
        tr, xx = [], []
        for k in range(5):
            q, v = parts[pref + str(k)]
            x = v[key]
            tr.append(q)
            xx.append(x)
            if leave_gate is None:
                groups = four[q]
                held_groups = range(4)
            else:
                groups = g[q]
                # With a zero feature vector the additive correction vanishes
                # exactly. Other inactive rows are masked out at deployment.
                delta[q] = 0.0
                held_groups = np.unique(groups[leave_gate[q] & (x != 0).any(1)])
            for j in held_groups:
                va = groups == j
                rows = q[~va]
                assert not np.intersect1d(g[rows], g[q[va]]).size
                delta[q[va]] = predict(x[~va], prior[rows], y[rows], x[va])
        if pref == "fold":
            rows = np.concatenate(tr)
            q, v = parts["full"]
            delta[q] = predict(np.vstack(xx), prior[rows], y[rows], v[key])
        np.testing.assert_array_equal(known, np.isfinite(delta[: len(y)]))
        shifts[pref] = delta
    return shifts


def scan(s, parts):
    ids, g, y, current, held, views, anchors, gates = s
    signed = []
    for key in parts["full"][1]:
        for w in (0, 2):
            shift = estimate(parts, key, w, s)
            if key == "signed":
                signed.append(shift)
            for gate in ("pay",) if key in ("spend", "escort", "hierarchy") else ("all", "pay", "zero"):
                d = {p: v * gates[gate] for p, v in shift.items()}
                yield f"{key}_{w}_{gate}", d

    # The first 30 comparisons led to six paying-companion probes and
    # three shrinkage comparisons on the no-positive-spend companion model.
    first, second = signed
    yield "signed_0_zero_half", {p: 0.5 * v * gates["zero"] for p, v in first.items()}
    yield "signed_average_zero", {p: 0.5 * (v + second[p]) * gates["zero"] for p, v in first.items()}
    yield (
        "signed_consensus_zero",
        {
            p: np.where(
                np.isfinite(v),
                np.where(v * second[p] > 0, np.sign(v) * np.minimum(abs(v), abs(second[p])), 0.0)
                * gates["zero"],
                np.nan,
            )
            for p, v in first.items()
        },
    )


def digest(ids, pred):
    table = pd.DataFrame(dict(PassengerId=ids, Transported=pred))
    return hashlib.sha256(table.to_csv(index=False).encode()).hexdigest()


def main():
    s = setup()
    ids, g, y, current, held, views, anchors, gates = s
    n = len(y)
    for a, b in zip(load()[:4], (ids, y, current, held)):
        np.testing.assert_array_equal(a, b)
    rels = relations(ids, g)
    parts = {tag: design(tag, s, rels) for tag in views}
    fingerprints = {
        json.loads(f.read_text()).get("file_sha256")
        for f in (ROOT / "reports").glob("*/online_attempts/*.json")
    }
    # Selection is adaptive. Use only the two retained recipes unless
    # --scan is requested to reprint all 39 development comparisons.
    if "--scan" in sys.argv:
        for name, d in scan(s, parts):
            print(name, stats(s, d), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    used = np.zeros(len(ids) - n, bool)
    for name, key, w, gate, rate in [
        ("spend_2_pay", "spend", 2, "pay", 1.0),
        ("signed_0_zero_half", "signed", 0, "zero", 0.5),
    ]:

        def model(**kwargs):
            raw = estimate(parts, key, w, s, **kwargs)
            return {p: v * gates[gate] * rate for p, v in raw.items()}

        d = model()
        summary = stats(s, d)
        spec = dict(ids=ids[n:], delta=d["fold"][n:], fold=d["fold"][:n], alt=d["alt"][:n])
        assert spec["delta"].shape == (4277,) and np.isfinite(spec["delta"]).all()
        for part in ("fold", "alt"):
            assert spec[part].shape == (8693,)
            np.testing.assert_array_equal(np.isfinite(spec[part]), anchors[part][2])
            assert summary[part][0] > summary[part][1]
        assert summary["matched"][0] >= summary["matched"][1]
        released = expit(odds(current[n:]) + spec["delta"]) >= 0.5
        # Equivalent odds threshold computed in probability space.
        np.testing.assert_array_equal(released, current[n:] + expit(spec["delta"]) >= 1.0)
        changes = released != (current[n:] >= 0.5)
        assert changes.sum() == summary["changes"] > 0 and not (used & changes).any()
        used |= changes
        signature = digest(ids[n:], released)
        print(name, summary, signature, "duplicate", signature in fingerprints, flush=True)
        path = OUT / (name + ".npz")
        if not path.exists():
            assert signature not in fingerprints
            np.savez_compressed(path, **spec)
        fingerprints.add(signature)
        with np.load(path) as saved:
            for k, a in spec.items():
                np.testing.assert_array_equal(a, saved[k])
        if "--sensitivity" in sys.argv:
            for seed in (103, 211, 431, 541, None):
                extra = model(seed=seed) if seed else model(leave_gate=gates[gate])
                np.testing.assert_array_equal(extra["fold"][n:], spec["delta"])
                print(name, seed or "leave-one-booking-out", stats(s, extra), flush=True)


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
