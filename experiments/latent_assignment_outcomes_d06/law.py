"""A one-to-one latent assignment shared by observed outcomes on both sides."""

from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from experiments.booking_bill_permanent_d05.law import log_partition
from experiments.booking_party_matching_d06.pairs import candidate_cells
from experiments.booking_soft_partner_d06.marginals import coefficients


def setup(full, left, right, groups, payer, sleep, prior_packet):
    cells = candidate_cells(full)
    pure = coefficients(full, left, right, cells)[:, 0]
    nslots = len(pure)
    geom = np.empty(nslots)
    uniform = np.empty(nslots)
    blocks = defaultdict(list)
    edge_ids, passengers, descriptors = [], [], []
    rows = defaultdict(list)
    for i, book in enumerate(groups):
        rows[book].append(i)
    reference = np.array([r.summary for r in full.values()])
    scale = np.maximum(np.nanstd(reference, axis=0), 0.05)
    offset = 0
    with np.load(prior_packet) as z:
        mode = z["modes"].tolist().index("real")
        edges, expected = z["edges"], z["p"][mode]
    for a, b in cells:
        n = len(a)
        slots = np.arange(offset, offset + n * n).reshape(n, n)
        np.testing.assert_array_equal(
            edges[slots.flatten()], np.c_[np.repeat(a, n), np.tile(b, n)]
        )
        geom[slots] = pure[slots] - 0.1 * np.log1p(np.abs(a[:, None] - b))
        uniform[slots] = 1.0 / n
        blocks[n].append(slots)
        for own, other, indices in ((a, b, slots), (b, a, slots.T)):
            values = np.array([full[k].summary for k in other])
            observed = np.isfinite(values)
            avg = np.nansum(values, axis=0) / np.maximum(1, observed.sum(0))
            d = np.clip(np.where(observed, values - avg, 0.0) / scale, -3.0, 3.0)
            for k, l in enumerate(own):
                for passenger in rows[l]:
                    passengers.extend([passenger] * n)
                    edge_ids.extend(indices[k])
                    descriptors.append(
                        np.column_stack([d, d * payer[passenger], d * sleep[passenger]])
                    )
        offset += n * n
    assert offset == nslots
    blocks = {n: np.stack(v) for n, v in blocks.items()}
    prior, logz = posterior(geom, blocks)
    np.testing.assert_allclose(prior, expected, atol=1e-12, rtol=1e-12)
    return (
        geom,
        blocks,
        prior,
        logz,
        uniform,
        np.asarray(passengers),
        np.asarray(edge_ids),
        np.vstack(descriptors),
    )


def posterior(score, blocks):
    probabilities = np.empty_like(score)
    logz = 0.0
    for n, slots in blocks.items():
        z, p = log_partition(score[slots], True)
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-10)
        np.testing.assert_allclose(p.sum(2), 1.0, atol=1e-10)
        probabilities[slots] = p
        logz += z.sum()
    return probabilities, logz


def fit(geometry, train, offset, training_y):
    scores, blocks, prior, base_logz, _, own, indices, design = geometry
    i = np.flatnonzero(train[own])
    x, z, y, slots = design[i], offset[own[i]], training_y[own[i]], indices[i]
    baseline = np.logaddexp(0.0, z) - y * z
    ridge = 16.0

    def update(beta, obs):
        eta = z + x @ beta
        # Remove the per-passenger constant likelihood common to every matching.
        ll = obs * (eta - z) - (np.logaddexp(0.0, eta) - np.logaddexp(0.0, z))
        edge_score = scores + np.bincount(slots, weights=ll, minlength=len(scores))
        return posterior(edge_score, blocks)

    beta = np.zeros(design.shape[1])
    resp = prior
    trace = [0.0]
    for _ in range(4):
        weights = resp[slots]

        def target(b):
            eta = z + x @ b
            loss = weights @ (
                np.logaddexp(0.0, eta) - y * eta - baseline
            ) + 0.5 * ridge * (b @ b)
            gradient = x.T @ (weights * (expit(eta) - y)) + ridge * b
            return loss, gradient

        solution = minimize(
            target,
            beta,
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1e-12, "maxiter": 180},
        )
        assert solution.success, solution.message
        beta = solution.x
        resp, logz = update(beta, y)
        value = logz - base_logz - 0.5 * ridge * (beta @ beta)
        assert value >= trace[-1] - 1e-6
        trace.append(float(value))
    return beta, resp, trace, update
