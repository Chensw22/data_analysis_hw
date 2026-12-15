"""Infer residual covariance components from distinct calibration bookings only."""

import json
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit, logit
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import nnls
from threadpoolctl import threadpool_limits
from experiments.local_d15.track_probit import cv, ct, sc, lin

PROTOCOL = "1bdf7b8b"
NAMES = ("adaptive", "omit_fare", "fixed", "reverse")
KERNELS = (
    "registration",
    "allocation",
    "price",
    "lane",
    "companions",
    "logit",
    "registration_allocation",
    "lane_logit",
)


def kernels(x, g, ids, p):
    assert "Transported" not in x

    def agree(field):
        a = x[field].fillna("?").to_numpy()
        return a[:, None] == a

    def kernel(z):
        d = cdist(z, z, "cityblock")
        return np.exp(-d, out=d)

    def prior(z):
        return np.bincount(g, weights=z)[g] - z

    def mask(w):
        return w[:, None] & w

    K = np.empty((len(KERNELS), len(p), len(p)), dtype=np.float32)
    age = x.Age.fillna(29).to_numpy(float)
    home = agree("HomePlanet")
    K[0] = kernel(age[:, None] / 8) * home * agree("CryoSleep")
    for field in ("Destination", "VIP"):
        K[0, ~agree(field)] *= np.exp(-1.0)
    fees = x[lin.FEES].to_numpy(float)
    missing = np.isnan(fees).sum(1)
    fee = np.nan_to_num(fees)
    amount = fee.sum(1)
    log = np.log1p(amount)
    paid = amount > 0
    K[1] = (
        kernel(np.c_[np.sqrt(fee / np.maximum(amount[:, None], 1)), log, missing])
        * home
        * (paid[:, None] == paid)
    )
    deck = agree("Deck")
    available = x.Deck.notna().to_numpy()
    K[2] = kernel(log[:, None] / 0.002) * home * deck * mask(available & paid & (missing == 0))
    num = x.CabinNumber.fillna(0).to_numpy(float)
    K[3] = kernel(num[:, None] / 80) * deck * agree("Side") * mask(available)
    size = np.bincount(g)[g]
    sleep = x.CryoSleep.eq("True").fillna(False).to_numpy(float)
    first = np.char.endswith(np.asarray(ids, dtype=str), "_01")
    K[4] = kernel(
        np.c_[
            size, prior(sleep), prior(paid), prior(age < 13), prior(age) / np.maximum(1, size - 1) / 15, first
        ]
    ) * mask(size > 1)
    K[5] = kernel(logit(p)[:, None])
    K[6] = K[0] * K[1]
    K[7] = K[3] * K[5]
    return K


def moments(K, t, group, r, w):
    a, b = np.triu_indices(len(t), k=1)
    keep = group[t[a]] != group[t[b]]
    a, b = a[keep], b[keep]
    H = np.zeros((len(K), len(K)))
    d = np.zeros(len(K))
    for start in range(0, len(a), 100000):
        stop = slice(start, start + 100000)
        i, j = a[stop], b[stop]
        U = K[:, t[i], t[j]].astype(float)
        d += U @ (r[i] * r[j])
        U *= np.sqrt(w[i] * w[j])
        H += U @ U.T

    def fit(idx):
        L = np.linalg.cholesky(H[np.ix_(idx, idx)] + 16.0 * np.eye(len(idx)))
        beta = np.zeros(len(K))
        beta[idx] = nnls(L.T, np.linalg.solve(L, d[idx]))[0]
        return beta

    full = np.arange(len(K))
    return np.stack([fit(full), fit(full[full != 2]), np.full(len(K), 1 / 32)])


def transfer(K, t, q, coef, r, w, by_view=False):
    # Solve in the equivalent symmetric system I + sqrt(W) C sqrt(W).
    S = np.zeros((len(t), len(t)))
    for a, k in zip(coef, K, strict=True):
        if a > 0:
            S += float(a) * k[np.ix_(t, t)].astype(float)
    root = np.sqrt(w)
    S *= root
    S *= root[:, None]
    S.flat[:: len(t) + 1] += 1.0
    alpha = root * cho_solve(cho_factor(S, check_finite=False), r / root, check_finite=False)
    parts = np.zeros((len(K), len(q)))
    for j, a in enumerate(coef):
        if a > 0:
            parts[j] = a * (K[j][np.ix_(q, t)].astype(float) @ alpha)
    return parts if by_view else parts.sum(0)


def solve(K, t, q, group, p, labels):
    r = labels - p[t]
    w = p[t] * (1.0 - p[t])
    coef = moments(K, t, group, r, w)
    a, b, c = [transfer(K, t, q, z, r, w) for z in coef]
    return np.stack([a, b, c, -a]), coef[0]


def run():
    x, y, g, ids = cv.b.load_manifest()
    f, final, _, hashes = sc.inputs(y, g, ids)
    n = len(y)
    pred = np.full((2, len(NAMES), n), np.nan)
    weights = {m: [] for m in (6, 12)}
    for j in range(3):
        i = np.flatnonzero(f % 3 == j)
        bank = np.flatnonzero(f % 3 != j)
        assert (
            not np.intersect1d(g[i], g[bank]).size
            and not np.isin(g[np.setdiff1d(np.arange(len(g)), i)], g[i]).any()
        )
        p = final[0, i]
        K = kernels(x.iloc[i], g[i], ids[i], p)
        for u, m in enumerate((6, 12)):
            for k in range(j, m, 3):
                t, q = np.flatnonzero(f[i] % m != k), np.flatnonzero(f[i] % m == k)
                cv.equal(i[q], np.flatnonzero(f % m == k))
                assert not np.intersect1d(g[i[t]], g[i[q]]).size
                delta, b = solve(K, t, q, g[i], p, y[i[t]])
                pred[u][:, i[q]] = expit(logit(final[u + 1, i[q]]) + delta)
                weights[m].append(dict(fold=k, n=len(t), coefficients=b.round(7).tolist()))
                print(m, k, b.round(3), flush=True)
        del K
    assert ((pred > 0) & (pred < 1)).all()
    parts = list(zip(final[1:], pred, strict=True))
    paid = x.TotalPaid.fillna(0).to_numpy(float)[:n] > 0
    stats, ok = ct.summarize(y, g, final, parts, paid, NAMES)
    for j, key in enumerate(NAMES):
        changes = []
        for ref, z in parts:
            a = (ref >= 0.5) == y
            b = (z[j] >= 0.5) == y
            tail = (ref <= 0.3) | (ref >= 0.7)
            changes.append(
                dict(
                    fixed=int((~a & b & tail).sum()),
                    harmed=int((a & ~b & tail).sum()),
                    max_change=float(abs(z[j] - ref)[tail].max()),
                )
            )
        stats[key]["tails"] = changes
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        kernels=KERNELS,
        weights=weights,
        stats=stats,
        advance=ok,
        limits="Estimates apply a first-order logit approximation. Both outer validation panels reuse development outcomes. No query labels enter the per-fold calibration.",
    )
    (cv.REPORT / "booking_covariance.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
