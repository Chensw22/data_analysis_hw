"""Evaluate angular votes conditionally on radial mass by an exact permutation variance."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from experiments.directional_donor_balance_d05.run import (
    inputs,
    spacing,
    rank_features,
    readout,
    weights,
    evidence,
    odds,
    states,
)
from experiments.booking_conformity_ranks_d04.run import representatives
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256

OUT = ART / "directional_vote_permutation_d05"
REPORT = ROOT / "reports" / OUT.name


def statistic(d, response):
    n, k = d.shape
    weights = d.reshape(n, 4, 8)
    v = response.reshape(n, 4, 8, -1)
    centered = v - v.mean(axis=2, keepdims=True)
    var = ((weights**2).sum(2)[:, :, None] * (centered**2).sum(2) / 7).sum(1)
    return (d[:, None] @ response)[:, 0] / np.sqrt(var + 1e-8)


def features(z, donor, ask, y, eta):
    tree = cKDTree(z[donor])
    rng = np.random.default_rng(184)
    radial = []
    std = []
    for start in range(0, len(ask), 144):
        x = z[ask[start : start + 144]]
        dist, ix = tree.query(x, k=32, workers=1)
        idx = donor[ix]
        delta = z[idx] - x[:, None]
        labels = y[idx]
        teacher = eta[idx]
        uniform = np.full(dist.shape, 1 / 32)
        ordinary = evidence(uniform, labels, teacher)
        responses = np.stack([labels, labels - expit(teacher)], axis=2)
        perm = rng.random((len(idx), 4, 8)).argsort(2)
        r = []
        scores = []
        for div in (dist, np.sqrt((dist**2).mean(1, keepdims=True))):
            v = delta / div[:, :, None].clip(1e-12)
            w = weights(v)
            tier = np.repeat(w.reshape(len(w), 4, 8).mean(2), 8, axis=1)
            d = w - tier
            np.testing.assert_allclose(d.reshape(len(w), 4, 8).sum(2), 0, atol=1e-12)
            null = np.take_along_axis(d.reshape(len(w), 4, 8), perm, axis=2).reshape(w.shape)
            scores.append([statistic(a, responses) for a in (d, null)])
            r.append(evidence(tier, labels, teacher) - ordinary)
        radial.append(r)
        std.append(scores)
    return np.concatenate(radial, axis=1), np.concatenate(std, axis=2)


def forecast(z, donor, cal, fit, q, y, state, eta):
    ask = np.r_[cal, fit, q]
    radius, offset = spacing(z, donor, y, ask)
    radial, score = features(z, donor, ask, y, eta)
    a = np.arange(len(cal))
    b = np.arange(len(cal), len(cal) + len(fit))
    end = np.arange(len(cal) + len(fit), len(ask))
    output = []
    for c, f in ((a, b), (b, a)):
        ix = np.r_[f, end]
        base = rank_features(radius[c], radius[ix], y[ask[c]], state[ask[c]], state[ask[ix]])
        forms = []
        for rad, stat in zip(radial, score, strict=True):
            base_rad = np.c_[base, rad[ix]]
            mats = [base_rad, *[np.c_[base_rad, arm[ix]] for arm in stat]]
            forms.append([readout(v, offset[ix], y[ask[f]], len(f)) for v in mats])
        output.append(forms)
    return np.stack(output)


def data(tag, ids, y):
    if not tag.startswith("alt"):
        return inputs(tag, ids, y)
    src = ART / "independent_booking_partition_d05" / f"fold{int(tag[3:])}.npz"
    with np.load(src) as z:
        t, q, s = z["t"], z["q"], z["anchor"]
        np.testing.assert_array_equal(z["labels"], y[t])
        np.testing.assert_array_equal(z["ids"], ids[q])
        coords = np.full((len(ids), z["coordinates"].shape[1]), np.nan)
        coords[np.r_[t, q]] = z["coordinates"]
        eta = np.full(len(ids), np.nan)
        eta[t], eta[q] = odds(z["train_p"]), odds(z["tree"])
    g = ids.astype("U4")
    rng = np.random.default_rng(441)
    donor = representatives(s, g, rng)
    rest = t[~np.isin(g[t], g[s])]
    cal, fit = np.array_split(rng.permutation(representatives(rest, g, rng)), 2)
    return t, q, coords, donor, cal, fit, None, eta, np.array([sha256(src)])


def run(tag, ids, y, state):
    t, q, z, donor, cal, fit, _, eta, source = data(tag, ids, y)
    dest = OUT / f"{tag}.npz"
    proto = sha256(REPORT / "protocol.json")
    if dest.exists():
        with np.load(dest) as f:
            np.testing.assert_array_equal(f["source"], source)
            assert f["protocol"].item() == proto
        return
    roles = np.r_[donor, cal, fit]
    assert np.isin(roles, t).all() and len(np.unique(ids[roles].astype("U4"))) == len(roles)
    p = forecast(z, donor, cal, fit, q, y, state, eta)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        ids=ids[q],
        q=q,
        t=t,
        labels=y[t],
        source=source,
        protocol=proto,
        p=p,
        donor=ids[donor],
        cal=ids[cal],
        fit=ids[fit],
    )
    tmp.replace(dest)
    print(tag, len(q), flush=True)


def verify():
    from itertools import permutations

    # All 8! permutations of one nonconstant distance tier; remaining tiers contribute zero.
    w = np.arange(8) * 0.02 - 0.07
    r = np.array([1, 0, 1, 0, 1, 1, 0, 0], float)
    ds = np.zeros((1, 32))
    ds[0, :8] = w
    response = np.zeros((1, 32, 1))
    response[0, :8, 0] = r
    exact = np.array([w @ r[list(p)] for p in permutations(range(8))])
    np.testing.assert_allclose(exact.mean(), 0, atol=1e-15)
    np.testing.assert_allclose(
        statistic(ds, response)[0, 0], (w @ r) / np.sqrt(exact.var() + 1e-8), atol=1e-12
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ids, y, *_ = load_booking_conformity()
    with threadpool_limits(1):
        verify()
        s = states(ids)
        for tag in sys.argv[1:]:
            run(tag, ids, y, s)
