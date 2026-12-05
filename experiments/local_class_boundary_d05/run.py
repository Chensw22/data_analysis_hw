"""Locate a query relative to the closest regularized points in two local class hulls."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from experiments.angular_booking_depth_d05.run import simplex, RIDGE
from experiments.local_receipt_geometry_d05.run import main
from scored_context_incumbent import ART

OUT = ART / "local_class_boundary_d05"
METHOD = """Take the 16 nearest distinct bookings from each transport class in the historical representation. Find the closest regularized pair of points in the two convex hulls by jointly solving for nonnegative, class-normalized coefficients. Center displacements on the query and normalize both classes by the same median distance. Use the signed projection onto the line connecting the two fitted support points, standardized by their squared separation plus a ridge floor. For the sham permute coefficients inside four distance tiers separately in each class, preserving donor identities, distances, class totals, and weight concentration. Calibrate the signed margin for both hypothetical outcomes in both original readout directions. Transfer at the existing quarter strength."""


def closest(x):
    n, _, k, d = x.shape
    v = np.concatenate([x[:, 0], -x[:, 1]], axis=1)
    gram = v @ v.transpose(0, 2, 1) + RIDGE * np.eye(2 * k)
    cap = np.max(abs(gram).sum(2), axis=1)
    momentum = ((np.sqrt(cap) - np.sqrt(RIDGE)) / (np.sqrt(cap) + np.sqrt(RIDGE)))[:, None]
    w = np.full((n, 2 * k), 1 / k)
    prev = w.copy()
    for i in range(350):
        u = w + momentum * (w - prev)
        g = (gram @ u[:, :, None])[:, :, 0]
        prev, w = w, simplex((u - g / cap[:, None]).reshape(2 * n, k)).reshape(n, 2 * k)
        if i % 10 == 9:
            grad = (gram @ w[:, :, None]).reshape(n, 2, k)
            gap = (grad * w.reshape(n, 2, k)).sum((1, 2)) - grad.min(2).sum(1)
            if gap.max() < 1e-5:
                break
    assert gap.max() < 1e-5, gap.max()
    return w.reshape(n, 2, k)


def margin(x, w):
    centers = (w[:, :, None] @ x)[:, :, 0]
    normal = centers[:, 1] - centers[:, 0]
    return -(centers.mean(1) * normal).sum(1) / ((normal * normal).sum(1) + RIDGE / x.shape[2])


def measure(z, donors, y, ask):
    clouds = [z[donors[y[donors] == j]] for j in (0, 1)]
    trees = [cKDTree(c) for c in clouds]
    rng = np.random.default_rng(993)
    arms = []
    for start in range(0, len(ask), 144):
        query = z[ask[start : start + 144]]
        neighbors = [tree.query(query, k=16, workers=1) for tree in trees]
        scale = np.median(np.concatenate([dist for dist, _ in neighbors], axis=1), axis=1).clip(1e-8)
        x = np.stack(
            [
                (cloud[idx] - query[:, None]) / scale[:, None, None]
                for cloud, (_, idx) in zip(clouds, neighbors, strict=True)
            ],
            axis=1,
        )
        w = closest(x)
        perm = rng.random((len(x), 2, 4, 4)).argsort(axis=3)
        p = np.take_along_axis(w.reshape(len(x), 2, 4, 4), perm, axis=3).reshape(w.shape)
        arms.append([margin(x, weights) for weights in (w, p)])
    real, null = np.concatenate(arms, axis=1)
    return np.stack([real, -real], axis=1), np.stack([null, -null], axis=1)


def verify():
    from scipy.optimize import minimize

    rng = np.random.default_rng(51)
    x = rng.normal(size=(5, 2, 8, 7))
    w = closest(x)
    np.testing.assert_allclose(w.sum(2), 1, atol=1e-12)
    np.testing.assert_allclose(margin(x, w), -margin(x[:, ::-1], closest(x[:, ::-1])), atol=1e-12)

    def obj(beta):
        coeff = beta.reshape(2, 8)
        centers = (coeff[:, None] @ x[0])[:, 0]
        return np.sum((centers[0] - centers[1]) ** 2) + RIDGE * (coeff**2).sum()

    opt = minimize(
        obj,
        np.full(16, 1 / 8),
        bounds=[(0, 1)] * 16,
        method="SLSQP",
        constraints=[dict(type="eq", fun=lambda b: b.reshape(2, 8).sum(1) - 1)],
        options={"ftol": 1e-12},
    )
    assert opt.success
    np.testing.assert_allclose(obj(w[0]), opt.fun, atol=1e-6)
    simple = np.array([[[[-2.0]] * 8, [[1.0]] * 8]])
    m = margin(simple, closest(simple))
    assert m[0] > 0


if __name__ == "__main__":
    with threadpool_limits(1):
        verify()
        main(
            measure=measure,
            out=OUT,
            method=METHOD,
            version="rank_first_local_class_boundary",
            control="radially shuffled support weights",
        )
