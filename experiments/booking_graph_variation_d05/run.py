"""Fit a robust graph penalty to booking-held residual logits and test relocated conductances."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.directional_vote_permutation_d05.run import data
from experiments.receipt_heterogeneity_d05.evaluate import odds
from experiments.independent_booking_partition_d05.assess import assess
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256

OUT = ART / "booking_graph_variation_d05"
REPORT = ROOT / "reports" / OUT.name
METHODS = ("combined", "narrow", "wide")
WIDTHS = (0.35, 1.0)
RIDGE = 0.08


def graph(coords, group, k=12):
    n = len(coords)
    tree = cKDTree(coords)
    radius = 32
    edge = np.empty((n, k), int)
    distance = np.empty((n, k))
    for start in range(0, n, 512):
        block = np.arange(start, min(start + 512, n))
        d, j = tree.query(coords[block], k=min(radius, n))
        for i, rr, near, dist in zip(block, coords[block], j, d, strict=True):
            while True:
                usable = group[near] != group[i]
                unique, first = np.unique(group[near[usable]], return_index=True)
                if len(unique) >= k:
                    break
                if len(near) == n:
                    raise ValueError("Fewer distinct donor bookings than required neighbors")
                dist, near = tree.query(rr, k=min(2 * len(near), n))
            take = np.flatnonzero(usable)[np.sort(first)[:k]]
            edge[i] = near[take]
            distance[i] = dist[take]
    assert (group[edge] != group[:, None]).all()
    assert (np.diff(np.sort(group[edge], axis=1), axis=1) != 0).all()
    scale = distance[:, -1].clip(1e-6)
    affinity = np.exp(-(distance**2) / (scale[:, None] * scale[edge]))
    src = np.repeat(np.arange(n), k)
    adj = csr_matrix((affinity.ravel(), (src, edge.ravel())), shape=(n, n))
    adj = adj.maximum(adj.T)
    from scipy.sparse import triu

    pairs = triu(adj, k=1, format="coo")
    left, right = pairs.row, pairs.col
    degree = np.asarray(adj.sum(axis=1)).ravel()
    weight = pairs.data / np.sqrt(degree[left] * degree[right])
    return left, right, weight


def curvature(d, width):
    return 1 / np.hypot(1, d / width)


def solve(offset, labels, observed, left, right, w, width=None, start=None):
    n = len(offset)

    def objective(x):
        fitted = offset[observed] + x[observed]
        mass = labels[:, 1]
        loss = np.dot(mass, np.logaddexp(0, fitted) - labels[:, 0] * fitted) + 0.5 * RIDGE * (x @ x)
        grad = RIDGE * x
        grad[observed] += mass * (expit(fitted) - labels[:, 0])
        delta = x[left] - x[right]
        if width is None:
            deriv = w * delta
            obj = 0.5 * delta @ deriv
        else:
            a = curvature(delta, width)
            deriv = w * delta * a
            obj = np.dot(w * (a / (1 + a)), delta**2)
        grad += np.bincount(left, weights=deriv, minlength=n) - np.bincount(right, weights=deriv, minlength=n)
        return loss + obj, grad

    init = np.zeros(n) if start is None else start
    result = minimize(
        objective,
        init,
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 4e-15, "gtol": 5e-7, "maxiter": 600, "maxcor": 12},
    )
    assert result.success and np.max(np.abs(result.jac)) < 1.5e-5, (result.message, np.max(abs(result.jac)))
    return result.x


def run(tag, ids, y):
    t, q, z, _, _, _, _, teacher, source = data(tag, ids, y)
    ix = np.r_[t, q]
    group = ids[ix].astype("U4")
    _, g = np.unique(group, return_inverse=True)
    eta = teacher[ix]
    left, right, w = graph(z[ix], g)
    train = np.arange(len(t))
    _, inverse, size = np.unique(g[train], return_inverse=True, return_counts=True)
    labels = np.column_stack([y[t], 1 / size[inverse]])
    assert not np.intersect1d(g[train], g[len(t) :]).size
    quad = solve(eta, labels, train, left, right, w)
    query_slice = slice(len(t), None)
    base = expit(eta[query_slice] + quad[query_slice])

    def bins(vals):
        return np.digitize(vals, np.quantile(vals, [0.25, 0.5, 0.75]))

    cells = (
        bins(w)
        + 4 * bins(abs(eta[left] - eta[right]))
        + 16 * ((left < len(t)).astype(int) + (right < len(t)))
    )
    rng = np.random.default_rng(427)
    perm = np.arange(len(left))
    for cell in np.unique(cells):
        chosen = np.flatnonzero(cells == cell)
        perm[chosen] = rng.permutation(chosen)
    np.testing.assert_array_equal(cells[perm], cells)
    forecasts = []
    quantiles = []
    replay_error = []
    for width in WIDTHS:
        x = solve(eta, labels, train, left, right, w, width, quad)
        conduct = curvature(x[left] - x[right], width)
        reconstructed = solve(eta, labels, train, left, right, w * conduct, start=quad)
        error = np.max(abs(x - reconstructed))
        assert error < 9e-5, error
        sham = solve(eta, labels, train, left, right, w * conduct[perm], start=quad)
        forecasts.append([expit(eta[query_slice] + v[query_slice]) for v in (x, sham)])
        replay_error.append(error)
        quantiles.append(np.quantile(conduct, [0, 0.1, 0.5, 0.9, 1]))
    path = OUT / f"{tag}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        ids=ids[q],
        q=q,
        t=t,
        labels=y[t],
        source=source,
        protocol=sha256(REPORT / "protocol.json"),
        base=base,
        p=forecasts,
        conductance=quantiles,
        edges=len(left),
        error=replay_error,
    )
    tmp.replace(path)
    print(tag, len(q), len(left), flush=True)


def read(tag, ids, y, t, q):
    t0, q0, *_, source = data(tag, ids, y)
    np.testing.assert_array_equal(t0, t)
    np.testing.assert_array_equal(q0, q)
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (("q", q), ("t", t), ("ids", ids[q]), ("labels", y[t]), ("source", source)):
            np.testing.assert_array_equal(z[k], v)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        assert z["edges"] >= 6 * (len(q) + len(t)) and np.max(z["error"]) < 9e-5
        curves = z["conductance"]
        assert (np.diff(curves, axis=1) >= 0).all() and ((curves > 0) & (curves <= 1)).all()
        p = z["p"]
        base = z["base"]
    assert p.shape == (2, 2, len(q)) and np.isfinite(p).all()
    avg = expit(odds(p).mean(0))
    return np.broadcast_to(base, (3, len(q))), np.concatenate([avg[None], p])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ids, y, *_ = load_booking_conformity()
    with threadpool_limits(1):
        for tag in sys.argv[1:]:
            if tag == "report":
                assess(OUT, REPORT, read, METHODS, "rank_first_booking_graph_variation")
            else:
                run(tag, ids, y)
