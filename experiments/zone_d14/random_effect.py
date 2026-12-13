"""Fit the spatial mean with correlated, integrated logit shocks per booking.

An unlabelled booking gets a marginal probability, never a fitted random effect.
The 1:1 latent variance ratio is fixed, also in the independence control.
"""

import json
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits

from experiments.zone_d14.run import data, graph, get_rows, score, odds, OUT


def integrated(x, prior, groups, t, q, y, eligible, independent, order=32):
    a = x[t]
    _, pos = np.unique(groups[t], return_inverse=True)
    if independent:
        pos = np.arange(len(t))
    k = len(t)
    membership = sparse.csr_matrix((np.ones(k), (pos, np.arange(k))))
    u, w = hermgauss(order)
    offsets = u * np.pi * np.sqrt(2 / 3)
    noise = eligible[t, None] * offsets
    w = w / np.sqrt(np.pi)
    rows, cols = (membership.T @ membership).nonzero()
    beta = np.zeros(a.shape[1])
    for _ in range(18):
        eta = (a @ beta)[:, None] + noise
        prob = expit(eta)
        ll = membership @ (y[t, None] * eta - np.logaddexp(0, eta))
        post = softmax(ll + np.log(w), axis=1)[pos]
        mean = (post * prob).sum(1)
        grad = a.T @ (mean - y[t]) + prior @ beta
        if abs(grad).max() < 1e-7:
            break
        centered = (prob - mean[:, None]) * np.sqrt(post)
        cov = (centered[rows] * centered[cols]).sum(1)
        h = sparse.diags((post * prob * (1 - prob)).sum(1)) - sparse.csr_matrix(
            (cov, (rows, cols)), shape=(k, k)
        )
        beta -= spsolve((prior + a.T @ h @ a).tocsc(), grad, permc_spec="COLAMD")
    assert np.max(abs(grad)) < 1e-6
    return odds(expit((x[q] @ beta)[:, None] + offsets) @ w)


def run():
    s = data()
    ids, g, y, held, bases, views = s
    n = len(y)
    models, eligible, gates = graph(ids, g, 0.5)
    (x, prior), pop = models["shared_field"]
    report = {}
    for control in [True, False]:
        pred = {k: np.zeros(len(ids)) for k in bases}
        for tag, (q, _) in views.items():
            t, check = get_rows(tag)
            np.testing.assert_array_equal(q, check)
            assert not np.intersect1d(g[t], g[q]).size
            p = "alt" if tag.startswith("alt") else "fold"
            a, b = t[pop[t]], q[eligible[q]]
            pred[p][b] = integrated(x, prior, g, a, b, y, eligible, control) - odds(bases[p][b])
        for scope in ("party", "solo", "all"):
            name = ("independent" if control else "joint") + "_" + scope
            d = {k: np.where(np.isfinite(bases[k]), v * gates[scope] * 0.75, np.nan) for k, v in pred.items()}
            r, _ = score(s, d)
            print(name, r, flush=True)
            report[name] = r
            if not control and all(r[k][0] > r[k][1] and r[k][2] > 0 for k in bases):
                np.savez_compressed(
                    OUT / (name + ".npz"),
                    ids=ids[n:],
                    delta=d["fold"][n:],
                    fold=d["fold"][:n],
                    alt=d["alt"][:n],
                )
    (OUT / "random_effect.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
