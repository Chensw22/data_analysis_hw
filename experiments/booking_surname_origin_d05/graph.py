"""Recover a missing origin from the connected booking–surname component."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scored_context_incumbent import ART

OUT = ART / "booking_surname_origin_d05"
REPORT = ROOT / "reports" / OUT.name
PLANETS = np.array(["Earth", "Europa", "Mars"])


def propagate(component, observed):
    table = pd.Series(observed).groupby(component)
    assert table.nunique().max() == 1
    return (
        table.transform("first")
        .astype("string")
        .map(dict(zip(PLANETS, range(3), strict=True)))
        .fillna(-1)
        .to_numpy(int)
    )


def graph():
    fields = ["PassengerId", "Name", "Cabin", "HomePlanet"]
    raw = pd.concat(
        [pd.read_csv(ROOT / f"data/official/{part}.csv", usecols=fields) for part in ("train", "test")],
        ignore_index=True,
    )
    ids = raw.PassengerId.to_numpy(str)
    surname = raw.Name.str.split().str[-1]
    g = pd.factorize(raw.PassengerId.str[:4])[0]
    surn = pd.factorize(surname)[0]
    named = surn >= 0
    off = g.max() + 1
    adj = coo_matrix(
        (np.ones(named.sum()), (g[named], off + surn[named])), shape=(off + surn.max() + 1,) * 2
    ).tocsr()
    _, c = connected_components(adj, directed=False)
    comp = c[g]
    origin = raw.HomePlanet
    obs = origin.map(dict(zip(PLANETS, range(3), strict=True))).fillna(-1).to_numpy(int)
    resolved = propagate(comp, origin)
    np.testing.assert_array_equal(obs[obs >= 0], resolved[obs >= 0])
    active = (obs < 0) & (resolved >= 0)
    size = np.bincount(g)[g]
    # Preserve all missing-home members of one booking together in the sham.
    ix = np.flatnonzero(active)
    booked = g[ix]
    group, first_ix, n = np.unique(booked, return_index=True, return_counts=True)
    rep = ix[first_ix]
    group_deck = raw.Cabin.str[0].groupby(g).first().fillna("?").to_numpy(str)
    strata = pd.DataFrame(dict(deck=group_deck[group], tier=np.minimum(size[rep], 3), missing=n))
    labels = resolved[rep].copy()
    rng = np.random.default_rng(993)
    for cell in strata.groupby(list(strata), sort=True).indices.values():
        labels[cell] = rng.permutation(labels[cell])
    null = resolved.copy()
    null[ix] = labels[np.searchsorted(group, booked)]
    assert (resolved[ix] == resolved[rep][np.searchsorted(group, booked)]).all()
    np.testing.assert_array_equal(np.bincount(null[ix]), np.bincount(resolved[ix]))
    return ids, g, surn, comp, origin, obs, resolved, null


def validate():
    ids, g, surn, component, origin, obs, r, null = graph()
    n = len(pd.read_csv(ROOT / "data/official/train.csv", usecols=["PassengerId"]))
    both = {}
    for which, keys in (("booking", g), ("surname", surn)):
        tests = []
        possible = np.unique(keys[keys >= 0])
        for fold in np.array_split(np.random.default_rng(870).permutation(possible), 10):
            held = np.isin(keys, fold) & (obs >= 0)
            masked = origin.mask(held)
            inferred = propagate(component, masked)
            supported = held & (inferred >= 0)
            assert (inferred[supported] == obs[supported]).all()
            tests.append(
                dict(
                    masked=int(held.sum()),
                    recovered=int(supported.sum()),
                    correct=int(((inferred == obs) & supported).sum()),
                )
            )
        both[which] = tests
    data = dict(
        components=len(np.unique(component)),
        components_with_observed_home=len(np.unique(component[obs >= 0])),
        masked_checks=both,
    )
    for name, rows in (("train", np.arange(n)), ("test", np.arange(n, len(ids)))):
        a = obs[rows] < 0
        data[name] = dict(
            missing=int(a.sum()),
            recovered=int((a & (r[rows] >= 0)).sum()),
            sham_changed=int((r[rows] != null[rows]).sum()),
        )
    (REPORT / "origin_recovery.json").write_text(json.dumps(data, indent=2) + "\n")
    print(data["train"], data["test"])


if __name__ == "__main__":
    validate()
