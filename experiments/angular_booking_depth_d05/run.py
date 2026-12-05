"""Measure whether nearby distinct bookings surround or lie to one side of a query."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from experiments.local_receipt_geometry_d05.run import main
from scored_context_incumbent import ART

OUT = ART / "angular_booking_depth_d05"
RIDGE = 0.35
METHOD = """In each transport class use the nearest 24 distinct donor bookings in the scored TabICL representation. Normalize each vector from the query to a donor. Measure the smallest squared norm of a convex combination of these unit directions, plus 0.35 times its squared deviation from uniform weights. This estimates angular one-sidedness while discouraging reliance on a single donor. In the matched control independently reflect each direction through the query; lengths and the uncentered second-moment matrix stay identical. Use the scored radial readout, both disjoint calibration/readout assignments and the existing quarter-strength transfer."""


def simplex(x):
    ordered = np.sort(x, axis=1)[:, ::-1]
    bounds = (np.cumsum(ordered, axis=1) - 1) / np.arange(1, x.shape[1] + 1)
    active = (ordered > bounds).sum(1) - 1
    return (x - bounds[np.arange(len(x)), active, None]).clip(0)


def depth(directions):
    n, k, _ = directions.shape
    gram = directions @ directions.transpose(0, 2, 1) + RIDGE * np.eye(k)
    upper = np.max(abs(gram).sum(2), axis=1)
    w = np.full((n, k), 1 / k)
    prev = w.copy()
    momentum = ((np.sqrt(upper) - np.sqrt(RIDGE)) / (np.sqrt(upper) + np.sqrt(RIDGE)))[:, None]
    for step in range(300):
        u = w + momentum * (w - prev)
        grad = (gram @ u[:, :, None])[:, :, 0]
        prev, w = w, simplex(u - grad / upper[:, None])
        if step % 10 == 9:
            g = (gram @ w[:, :, None])[:, :, 0]
            gap = (g * w).sum(1) - g.min(1)
            if gap.max() < 1e-5:
                break
    assert gap.max() < 1e-5, gap.max()
    value = (g * w).sum(1) - RIDGE / k
    return value.clip(0)


def measure(z, donors, y, ask):
    true = []
    null = []
    for label in (0, 1):
        cloud = z[donors[y[donors] == label]]
        tree = cKDTree(cloud)
        rng = np.random.default_rng(8813 + label)
        genuine = []
        fake = []
        for begin in range(0, len(ask), 192):
            part = z[ask[begin : begin + 192]]
            dist, near = tree.query(part, k=24, workers=1)
            rays = (cloud[near] - part[:, None]) / np.maximum(dist[:, :, None], 1e-12)
            signs = rng.choice([-1.0, 1.0], size=dist.shape)
            genuine.append(depth(rays))
            fake.append(depth(signs[:, :, None] * rays))
        true.append(np.concatenate(genuine))
        null.append(np.concatenate(fake))
    return np.column_stack(true), np.column_stack(null)


def verify():
    single = np.repeat(np.array([[[1.0, 0.0]]]), 24, axis=1)
    np.testing.assert_allclose(depth(single), 1, atol=1e-12)
    both = single.copy()
    both[:, ::2] *= -1
    np.testing.assert_allclose(depth(both), 0, atol=1e-12)
    rng = np.random.default_rng(120)
    rays = rng.normal(size=(6, 24, 8))
    rays /= np.linalg.norm(rays, axis=2, keepdims=True)
    old = depth(rays)
    orthogonal = np.linalg.qr(rng.normal(size=(8, 8)))[0]
    np.testing.assert_allclose(depth(rays[:, ::-1] @ orthogonal), old, atol=1e-12)
    from scipy.optimize import minimize

    cloud = rays[0]
    res = minimize(
        lambda w: np.sum((w @ cloud) ** 2) + RIDGE * np.sum((w - 1 / len(w)) ** 2),
        np.full(24, 1 / 24),
        bounds=[(0, 1)] * 24,
        constraints=[dict(type="eq", fun=lambda w: w.sum() - 1)],
        method="SLSQP",
        options=dict(ftol=1e-12),
    )
    assert res.success
    np.testing.assert_allclose(old[0], res.fun, atol=1e-6)


if __name__ == "__main__":
    with threadpool_limits(1):
        verify()
        main(
            measure=measure,
            out=OUT,
            version="rank_first_angular_booking_depth",
            method=METHOD,
            control="orientation-reflected donors",
        )
