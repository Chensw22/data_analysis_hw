"""Fit antisymmetric conditional receipt comparisons on unrelated, jointly held-out passengers."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.sparse import coo_matrix, eye
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_party_matching_d06.export_secondary import features
from experiments.catboost_single_missing_d03.run import FEES
from experiments.matched_partner_outcome_d06.run import nuisance, REPORT as PRIOR
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256
from scored_partner_incumbent import load

NAME = "basket_pair_laplacian_d06"
OUT, REPORT = ROOT / "artifacts" / NAME, ROOT / "reports" / NAME
ARMS = ("paired", "shuffled", "independent", "pair_minus_independent")


def graph(raw, g):
    fees = raw[FEES].to_numpy(float)
    ages = raw.Age.to_numpy()
    cabins = raw.CabinNumber.to_numpy()
    cols = ["HomePlanet", "Destination", "Deck", "Side"]
    use = (
        np.isfinite(fees).all(1)
        & (fees > 0).any(1)
        & np.isfinite(ages)
        & np.isfinite(cabins)
        & raw.CryoSleep.eq("False").to_numpy()
        & raw[cols].ne("?").all(axis=1).to_numpy()
    )
    ix = np.flatnonzero(use)
    k = raw.iloc[ix][cols].assign(multi=raw.BookingSize.iloc[ix] > 1)
    a = []
    for bucket in k.groupby(list(k.columns), sort=True).indices.values():
        left, right = (
            ix[bucket][np.triu_indices(len(bucket), 1)[0]],
            ix[bucket][np.triu_indices(len(bucket), 1)[1]],
        )
        ok = (
            (g[left] != g[right])
            & (abs(ages[left] - ages[right]) <= 8)
            & (abs(cabins[left] - cabins[right]) <= 180)
        )
        a.append(np.column_stack([left[ok], right[ok]]))
    return np.vstack(a), ix


def bills(values):
    return np.column_stack(
        [np.log1p(values) / 8, values / values.sum(1, keepdims=True).clip(1), (values > 0).astype(float)]
    )


def pairs(z, receipt, e):
    i, j = e.T
    a, b = receipt[i], receipt[j]
    d = a - b
    u, v = np.triu_indices(5, 1)
    wedge = a[:, u] * b[:, v] - a[:, v] * b[:, u]
    distance = np.linalg.norm(d[:, :5], axis=1, keepdims=True)
    simple = z[i] - z[j]
    return simple, np.column_stack([simple, d, wedge, d[:, :5] * distance])


def fit(a, y, offset, w):
    w = w / w.sum()

    def loss(beta):
        v = offset + a @ beta
        return (
            w @ (np.logaddexp(0, v) - y * v) + 0.0075 * (beta @ beta),
            a.T @ (w * (expit(v) - y)) + 0.015 * beta,
        )

    op = minimize(
        loss, np.zeros(a.shape[1]), jac=True, method="L-BFGS-B", options=dict(ftol=1e-12, gtol=1e-8)
    )
    assert op.success
    return op.x


def laplacian(q, edges, deltas):
    index = np.full(max(int(q.max()), int(edges.max()) if len(edges) else 0) + 1, -1, int)
    index[q] = np.arange(len(q))
    v = index[edges]
    assert (v >= 0).all()
    deg = np.bincount(v.ravel(), minlength=len(q))
    w = 1 / np.sqrt(deg[v[:, 0]] * deg[v[:, 1]])
    ix = np.arange(len(v))
    incidence = coo_matrix(
        (np.r_[np.ones(len(v)), -np.ones(len(v))], (np.r_[ix, ix], np.r_[v[:, 0], v[:, 1]])),
        shape=(len(v), len(q)),
    ).tocsr()
    lap = incidence.T @ incidence.multiply(w[:, None])
    system = lap + eye(len(q), format="csr")
    rhs = incidence.T @ (w[:, None] * deltas.T)
    values = spsolve(system.tocsc(), rhs)
    residual = float(abs(system @ values - rhs).max())
    _, group = connected_components(lap, directed=False)
    sums = max(abs(np.bincount(group, weights=col)).max() for col in values.T)
    assert residual < 1e-9 and sums < 1e-9
    np.testing.assert_array_equal(values[deg == 0], 0)
    return values.T, dict(
        edges=len(v),
        covered=int((deg > 0).sum()),
        components=int(len(np.unique(group[deg > 0]))),
        max_residual=residual,
        max_component_sum=float(sums),
    )


def run(tag, x, full, y, ids, g, edges, eligible, parent):
    t, q = get_rows(tag)
    assert not np.isin(g[t], g[q]).any()
    if tag == "full":
        p = nuisance(full, y, g, t, q)
        source = sha256(Path(sys.modules[nuisance.__module__].__file__))
    else:
        prior = ROOT / "artifacts/matched_partner_outcome_d06" / (tag + ".npz")
        with np.load(prior) as z:
            for key, val in [("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t])]:
                np.testing.assert_array_equal(z[key], val)
            assert z["protocol"].item() == sha256(PRIOR / "protocol.json")
            p = np.full(len(ids), np.nan)
            p[np.r_[t, q]] = z["p"]
        source = sha256(prior)
    window = (g - 1) // 64
    split = np.full(len(ids), -1, int)
    perm = np.random.default_rng(29627).permutation(np.unique(window[t]))
    for k, held in enumerate(np.array_split(perm, 3)):
        split[t[np.isin(window[t], held)]] = k
    assert (split[t] >= 0).all() and (split[q] == -1).all()
    training = edges[(split[edges[:, 0]] >= 0) & (split[edges[:, 0]] == split[edges[:, 1]])]
    test = edges[np.isin(edges[:, 0], q) & np.isin(edges[:, 1], q)]
    # Only this training subset reads outcomes. The query-only graph retains mixed and same outcomes alike.
    train = training[y[training[:, 0]] != y[training[:, 1]]]
    risk = logit(np.clip(p, 1e-7, 1 - 1e-7))
    z = np.column_stack([x.Age.to_numpy() / 8, x.CabinNumber.to_numpy() / 180])
    fees = x[FEES].to_numpy(float)
    real = np.zeros((len(x), 15))
    real[eligible] = bills(fees[eligible])
    sham = real.copy()
    rows = np.intersect1d(t, eligible)
    cost = fees[rows].sum(1)
    bands = pd.MultiIndex.from_arrays(
        [
            split[rows],
            x.HomePlanet.iloc[rows],
            np.minimum((p[rows] * 5).astype(int), 4),
            np.searchsorted(np.quantile(cost, [1 / 3, 2 / 3]), cost),
        ]
    )
    codes, _ = pd.factorize(bands)
    rng = np.random.default_rng(62715)
    for c in np.unique(codes):
        members = rows[codes == c]
        sham[members] = real[rng.permutation(members)]
    t0, tr = pairs(z, real, train)
    _, ts = pairs(z, sham, train)
    q0, qr = pairs(z, real, test)
    rev0, rev = pairs(z, real, test[:, ::-1])
    np.testing.assert_allclose(rev, -qr, atol=1e-14)
    deg = np.bincount(train.ravel(), minlength=len(ids))
    a, b = train.T
    off = risk[a] - risk[b]
    w = 1 / np.sqrt(deg[a] * deg[b])
    qleft, qright = test.T
    qrisk = risk[qleft] - risk[qright]
    base = q0 @ fit(t0, y[a], off, w)
    fitted = [fit(mat, y[a], off, w) for mat in (tr, ts)]
    pair_pred = np.stack([qr @ coef for coef in fitted])
    np.testing.assert_allclose(expit(qrisk + pair_pred[0]) + expit(-qrisk + rev @ fitted[0]), 1, atol=2e-15)
    # Individual model uses all graph participants before looking at their labels.
    participants = np.unique(training)
    z0 = z[participants] - z[participants].mean(0)
    rec = real[participants] - real[participants].mean(0)
    one = np.ones(len(participants))
    point0 = fit(z0, y[participants], risk[participants], one)
    point = fit(np.c_[z0, rec], y[participants], risk[participants], one)
    point_change = np.column_stack([q0, real[qleft] - real[qright]]) @ point - q0 @ point0
    d = pair_pred - base
    diffs = np.vstack([d, point_change, d[0] - point_change])
    shifts, audit = laplacian(q, test, diffs)
    np.testing.assert_allclose(shifts[3], shifts[0] - shifts[2], atol=1e-12)
    deltafees = fees[qleft] - fees[qright]
    sign = np.array([-1 if c in ("RoomService", "Spa", "VRDeck") else 1 for c in FEES])
    direction = deltafees * sign
    audit.update(
        training_edges=len(training),
        discordant_training_edges=len(train),
        shuffled_passengers=int(np.any(sham[rows] != real[rows], axis=1).sum()),
        incomparable_edges=int((~((direction >= 0).all(1) | (direction <= 0).all(1))).sum()),
    )
    dst = OUT / (tag + ".npz")
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        shifts=shifts,
        p=p[q],
        parent=parent[q],
        e=test,
        edge_logits=np.vstack(
            [qrisk, qrisk + base, qrisk + pair_pred[0], qrisk + pair_pred[1], qrisk + base + point_change]
        ),
        audit=json.dumps(audit),
        protocol=sha256(REPORT / "protocol.json"),
        source=source,
        run=sha256(Path(__file__)),
    )
    tmp.replace(dst)
    print(tag, len(train), len(test), audit["covered"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        raw, extra, y, g, ids = features()
        x = pd.concat([raw, extra], axis=1)
        e, v = graph(raw, g)
        ii, truth, parent, _, _ = load()
        ai, _, alt, _, _ = load(alternate=True)
        np.testing.assert_array_equal(ii, ids)
        np.testing.assert_array_equal(ai, ids)
        np.testing.assert_array_equal(truth, y)
        np.testing.assert_array_equal(parent[len(y) :], alt[len(y) :])
        for tag in sys.argv[1:]:
            run(tag, raw, x, y, ids, g, e, v, alt if tag.startswith("alt") else parent)
