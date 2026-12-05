"""Marginalize a hidden two-state field exactly on a spanning forest of different bookings."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, connected_components, breadth_first_order
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits
from experiments.booking_graph_variation_d05.run import graph, data, odds
from experiments.replicated_exclusion_d05.run import states
from experiments.independent_booking_partition_d05.assess import assess
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256

OUT = ART / "booking_latent_forest_d05"
REPORT = ROOT / "reports" / OUT.name
AMPS = np.array([0, 0.7, 0.7, 0.7, 1.6, 1.6, 1.6])
RHO = np.array([0, 0.45, 0.8, 0.95, 0.45, 0.8, 0.95])
MASS = np.array([1 / 3, *([1 / 9] * 6)])
METHODS = ("combined", "first_bank_evidence", "second_bank_evidence")


def forest(z, g):
    l, r, w = graph(z, g)
    n = len(z)
    edges = coo_matrix((-w, (l, r)), shape=(n, n)).tocsr()
    mst = minimum_spanning_tree(edges)
    support = -(mst + mst.T)
    count, labels = connected_components(support, directed=False)
    parent = np.full(n, -1, int)
    depth = np.zeros(n, int)
    edge = np.zeros(n)
    for component in range(count):
        root = np.flatnonzero(labels == component)[0]
        order, pred = breadth_first_order(support, root, directed=False)
        children = order[1:]
        parent[children] = pred[children]
        for child in children:
            depth[child] = depth[parent[child]] + 1
        if len(children):
            edge[children] = np.asarray(support[children, parent[children]]).ravel()
    assert (parent < 0).sum() == count and mst.nnz == n - count
    strength = (edge / np.median(w)).clip(0, 1)
    degree = np.asarray((support > 0).sum(1)).ravel()
    levels = [np.flatnonzero(depth == d) for d in range(int(depth.max()) + 1)]
    return parent, levels, strength, degree


def conditional(p):
    eta = odds(p)[:, None]
    lo = eta - AMPS
    hi = eta + AMPS
    for _ in range(45):
        mu = (hi + lo) / 2
        average = (expit(mu - AMPS) + expit(mu + AMPS)) / 2
        lo = np.where(average < p[:, None], mu, lo)
        hi = np.where(average >= p[:, None], mu, hi)
    conditional_p = expit(np.stack([mu - AMPS, mu + AMPS], axis=2))
    np.testing.assert_allclose(conditional_p.mean(2), p[:, None] * np.ones((1, len(AMPS))), atol=2e-12)
    return conditional_p


def messages(emission, parent, levels, strength):
    up = emission.copy()
    inward = np.zeros_like(up)
    copy = (1 + strength[:, None] * RHO) / 2
    log_s = np.log(copy)
    log_f = np.log1p(-copy)

    def shift(x, child):
        return np.logaddexp(x + log_s[child, :, None], x[:, :, ::-1] + log_f[child, :, None])

    for children in levels[:0:-1]:
        inward[children] = shift(up[children], children)
        np.add.at(up, parent[children], inward[children])
    evidence = (np.logaddexp(up[levels[0], :, 0], up[levels[0], :, 1]) - np.log(2)).sum(0)
    total = up.copy()
    for children in levels[1:]:
        rest = total[parent[children]] - inward[children]
        total[children] += shift(rest, children)
    return evidence, expit(total[:, :, 1] - total[:, :, 0])


def permute(bank, state, risk, degree, rng):
    perm = bank.copy()
    frame = pd.DataFrame(
        dict(
            state=state[bank],
            risk=np.digitize(risk[bank], np.quantile(risk[bank], np.arange(1, 8) / 8)),
            leaf=degree[bank] == 1,
        )
    )
    for ids in frame.groupby(list(frame), sort=True).indices.values():
        perm[ids] = rng.permutation(perm[ids])
    np.testing.assert_array_equal(np.sort(perm), np.sort(bank))
    return perm


def run(tag, ids, y, state):
    t, q, z, _, cal, fit, _, eta, source = data(tag, ids, y)
    ix = np.r_[cal, fit, q]
    g = ids[ix].astype("U4")
    _, group = np.unique(g, return_inverse=True)
    assert (
        not np.isin(g[: len(cal)], g[len(cal) :]).any()
        and not np.isin(g[len(cal) : len(cal) + len(fit)], g[len(cal) + len(fit) :]).any()
    )
    parent, levels, w, degree = forest(z[ix], group)
    p = expit(eta[ix])
    model = conditional(p)
    a = np.arange(len(cal))
    b = np.arange(len(cal), len(cal) + len(fit))
    end = np.arange(len(a) + len(b), len(ix))
    rng = np.random.default_rng(4170)
    results = []
    mixtures = []
    for bank in (a, b):
        reports = []
        for targets in (bank, permute(bank, state[ix], p, degree, rng)):
            label = y[ix[targets]].astype(bool)
            emission = np.zeros_like(model)
            emission[bank] = np.where(label[:, None, None], np.log(model[bank]), np.log1p(-model[bank]))
            evidence, positive = messages(emission, parent, levels, w)
            null_score = np.where(label, np.log(p[bank]), np.log1p(-p[bank])).sum()
            np.testing.assert_allclose(evidence[0], null_score, atol=1e-8)
            posterior = softmax(np.log(MASS) + evidence - evidence[0])
            output = model[end, :, 0] + positive[end] * (model[end, :, 1] - model[end, :, 0])
            np.testing.assert_allclose(output[:, 0], p[end], atol=1e-10)
            reports.append((posterior, output))
        results.append(reports)
    out = []
    for j in (0, 1):
        out.append([results[1 - j][arm][1] @ results[j][arm][0] for arm in (0, 1)])
        mixtures.append([results[j][arm][0] for arm in (0, 1)])
    dest = OUT / f"{tag}.npz"
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        source=source,
        cal=cal,
        fit=fit,
        base=p[end],
        mix=mixtures,
        p=out,
        components=len(levels[0]),
        depth=len(levels) - 1,
        protocol=sha256(REPORT / "protocol.json"),
    )
    tmp.replace(dest)
    print(tag, len(q), len(levels), flush=True)


def read(tag, ids, y, t, q):
    t0, q0, _, _, cal, fit, _, eta, source = data(tag, ids, y)
    np.testing.assert_array_equal(t0, t)
    np.testing.assert_array_equal(q0, q)
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("source", source),
            ("cal", cal),
            ("fit", fit),
            ("base", expit(eta[q])),
        ):
            np.testing.assert_array_equal(z[k], v)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        p = z["p"]
        base = z["base"]
        np.testing.assert_allclose(z["mix"].sum(-1), 1)
    assert p.shape == (2, 2, len(q)) and np.all((p > 0) & (p < 1))
    return np.broadcast_to(base, (3, len(q))), np.concatenate([expit(odds(p).mean(0))[None], p])


def verify():
    from itertools import product

    p = np.array([0.21, 0.85, 0.52, 0.4, 0.13])
    m = conditional(p)
    parent = np.array([-1, 0, 0, 1, -1])
    w = np.array([0, 0.7, 1, 0.83, 0])
    levels = [np.array([0, 4]), np.array([1, 2]), np.array([3])]
    emission = np.zeros_like(m)
    emission[0] = np.log(m[0])
    emission[3] = np.log1p(-m[3])
    evidence, positive = messages(emission, parent, levels, w)
    configs = np.array(list(product((0, 1), repeat=len(p))))
    for h, rho in enumerate(RHO):
        power = np.full(len(configs), 0.25)
        for j in [1, 2, 3]:
            power *= np.where(configs[:, j] == configs[:, parent[j]], 1 + rho * w[j], 1 - rho * w[j]) / 2
        for j in range(len(p)):
            power *= np.exp(emission[j, h, configs[:, j]])
        np.testing.assert_allclose(evidence[h], np.log(power.sum()), atol=1e-12)
        np.testing.assert_allclose(positive[:, h], power @ configs / power.sum(), atol=1e-12)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ids, y, *_ = load_booking_conformity()
    state = states(ids)
    with threadpool_limits(1):
        verify()
        for tag in sys.argv[1:]:
            if tag == "report":
                assess(OUT, REPORT, read, METHODS, "rank_first_booking_latent_forest")
            else:
                run(tag, ids, y, state)
