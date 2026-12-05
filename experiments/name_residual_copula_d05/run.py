"""Estimate cross-booking name effects with marginal-preserving binary covariances."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, ndtri
from threadpoolctl import threadpool_limits
from experiments.booking_surname_origin_d05.graph import graph
from experiments.receipt_heterogeneity_d05.evaluate import odds
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "name_residual_copula_d05"
REPORT = ROOT / "reports" / OUT.name
NODES, WEIGHTS = np.polynomial.legendre.leggauss(12)


def phi(a, b, r):
    return np.exp(-(a * a - 2 * r * a * b + b * b) / (2 * (1 - r * r))) / (2 * np.pi * np.sqrt(1 - r * r))


def covariance(a, b, r):
    r = np.asarray(r)
    u = r[..., None] * (NODES + 1) / 2
    return r / 2 * (phi(a[..., None], b[..., None], u) @ WEIGHTS)


def names(ids):
    roster, groups, surn, component, _, _, home, _ = graph()
    np.testing.assert_array_equal(roster, ids)
    cols = ["PassengerId", "Name", "CryoSleep", "RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
    x = pd.concat(
        [pd.read_csv(ROOT / f"data/official/{s}.csv", usecols=cols) for s in ("train", "test")],
        ignore_index=True,
    )
    np.testing.assert_array_equal(x.PassengerId, ids)
    first = pd.factorize(x.Name.str.split().str[0])[0]
    key = np.column_stack([first, surn, component])
    paid = (x[cols[3:]].to_numpy(float) > 0).any(1)
    return groups, home, key, x.CryoSleep.astype("string").fillna("?").to_numpy(str), paid


def links(key, bank):
    look = []
    for col in key.T:
        d = defaultdict(list)
        for i, v in enumerate(col[bank]):
            if v >= 0:
                d[v].append(i)
        look.append(d)
    pairs = set()
    for d in look:
        for group in d.values():
            pairs.update(combinations(group, 2))
    i, j = np.asarray(sorted(pairs)).T
    match = (key[bank[i]] == key[bank[j]]) & (key[bank[i]] >= 0)
    return look, i, j, match


def calibrate(p, y, h, q, hq):
    def design(p, h):
        return np.column_stack([np.ones(len(h)), odds(p), h[:, None] == np.arange(3)])

    x = design(p, h)
    z = odds(p)

    def obj(w):
        eta = z + x @ w
        regular = np.array([2.0, 15.0, 12.0, 12.0, 12.0])
        return (np.logaddexp(0, eta) - y * eta).sum() + 0.5 * regular @ (w * w), x.T @ (
            expit(eta) - y
        ) + regular * w

    res = minimize(obj, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    assert res.success, res.message
    return expit(z + x @ res.x).clip(1e-5, 1 - 1e-5), expit(odds(q) + design(q, hq) @ res.x).clip(
        1e-5, 1 - 1e-5
    )


def estimate(margin, y, i, j, match):
    z = ndtri(margin)
    a, b = z[i], z[j]
    observed = np.where(y, margin, 1 - margin)
    both = observed[i] * observed[j]
    s = np.where(y[i] == y[j], 1.0, -1.0)
    degree = np.bincount(np.r_[i, j], minlength=len(y))
    weights = 1 / np.maximum(degree[i], degree[j])

    def obj(w):
        r = match @ w
        mass = both + s * covariance(a, b, r)
        assert np.all(mass > 0)
        return -weights @ np.log(mass) + 4 * w @ w, -(match.T @ (weights * s * phi(a, b, r) / mass)) + 8 * w

    res = minimize(
        obj,
        np.zeros(3),
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 0.8)] * 3,
        constraints=[dict(type="ineq", fun=lambda w: 0.8 - w.sum(), jac=lambda w: -np.ones(3))],
        options=dict(ftol=1e-9, maxiter=150),
    )
    assert res.success, res.message
    return res.x


def predict(p, d, y, bank, q, key, lookup, w):
    z = ndtri(p)
    ask = ndtri(d)
    out = d.copy()
    votes = np.zeros(len(q), int)
    for i, idx in enumerate(q):
        selected = sorted(set().union(*(l.get(token, ()) for l, token in zip(lookup, key[idx], strict=True))))
        if not selected:
            continue
        members = key[bank[selected]]
        hit = ((key[idx] == members) & (key[idx] >= 0)) @ w
        votes[i] = len(selected)
        if not hit.any():
            continue
        v = z[selected]
        mid = p[selected]
        cross = covariance(ask[i], v, hit)
        mat = ((members[:, None, :] == members[None, :, :]) & (members[:, None, :] >= 0)) @ w
        c = covariance(v[:, None], v[None, :], mat)
        np.fill_diagonal(c, mid * (1 - mid))
        out[i] = d[i] + cross @ np.linalg.solve(c, y[selected] - mid)
    return out.clip(1e-6, 1 - 1e-6), votes


def run(tag, ids, y, t, q, g, home, key, sleep, paid):
    src = ART / "view_disagreement_codes_d05" / f"{tag}_teachers.npz"
    with np.load(src) as z:
        np.testing.assert_array_equal(ids[np.r_[t, q]], z["ids"])
        np.testing.assert_array_equal(y[t], z["labels"])
        training, query = np.split(z["prob"][0], [len(t)])
    dest = OUT / f"{tag}.npz"
    proto = sha256(REPORT / "protocol.json")
    if dest.exists():
        with np.load(dest) as z:
            assert z["source"].item() == sha256(src) and z["protocol"].item() == proto
        return
    rng = np.random.default_rng(783)
    sequence = rng.permutation(t)
    _, at = np.unique(g[sequence], return_index=True)
    banks = np.array_split(rng.permutation(sequence[at]), 2)
    assert len(np.unique(g[np.r_[*banks]])) == sum(map(len, banks))
    output = []
    saved = {}
    for ib, bank in enumerate(banks):
        lookup, i, j, match = links(key, bank)
        p = training[np.searchsorted(t, bank)]
        target = y[bank].astype(int)
        frame = pd.DataFrame(
            dict(
                home=home[bank],
                sleep=sleep[bank],
                paid=paid[bank],
                risk=np.digitize(p, np.quantile(p, [0.2, 0.4, 0.6, 0.8])),
            )
        )
        shuffle = np.arange(len(bank))
        for cell in frame.groupby(list(frame), sort=True).indices.values():
            shuffle[cell] = rng.permutation(cell)
        arm = []
        weights = []
        for it in (np.arange(len(bank)), shuffle):
            d, base = calibrate(p[it], target[it], home[bank], query, home[q])
            w = estimate(d, target[it], i, j, match)
            res, n = predict(d, base, target[it], bank, q, key, lookup, w)
            arm.append([base, res])
            weights.append(w)
        output.append(arm)
        saved.update(
            {
                f"bank{ib}": bank,
                f"bank_labels{ib}": y[bank],
                f"shuffle{ib}": shuffle,
                f"weight{ib}": weights,
                f"counts{ib}": n,
                f"pairs{ib}": int(len(i)),
            }
        )
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, t=t, q=q, ids=ids[q], labels=y[t], p=output, source=sha256(src), protocol=proto, **saved
    )
    tmp.replace(dest)
    print(tag, saved["weight0"][0], saved["weight1"][0], flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ids, y, _, _, _ = load_booking_conformity()
    data = names(ids)
    with threadpool_limits(1):
        for tag in sys.argv[1:]:
            with np.load(ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz") as z:
                run(tag, ids, y, z["train"], z["q"], *data)
