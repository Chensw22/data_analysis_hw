"""Infer a passenger's latent residual using the joint covariance of nearby bookings."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from experiments.directional_donor_balance_d05.run import inputs
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "local_residual_process_d05"
REPORT = ROOT / "reports" / OUT.name
PARAMETERS = ((0.6, 0.7), (1.3, 0.7), (1.3, 1.4))
GH, PROB = np.polynomial.hermite.hermgauss(24)
GH *= np.sqrt(2.0)
PROB /= np.sqrt(np.pi)


def integrate(center, variance):
    return expit(center[..., None] + np.sqrt(variance)[..., None] * GH) @ PROB


def location(logit, sd):
    p = expit(logit)
    eta = logit.copy()
    for _ in range(8):
        values = expit(eta[..., None] + sd * GH)
        error = values @ PROB - p
        if np.max(abs(error)) < 2e-13:
            break
        eta -= error / ((values * (1 - values)) @ PROB)
    np.testing.assert_allclose(integrate(eta, np.full_like(eta, sd**2)), p, atol=1e-11)
    return eta


def posterior(offset, outcome, kernel, cross, initial, sd):
    n, k = outcome.shape
    eye = np.eye(k)
    f = np.zeros((n, k))
    for it in range(35):
        p = expit(offset + f)
        w = p * (1 - p)
        root = np.sqrt(w)
        a = eye + kernel * root[:, :, None] * root[:, None, :]
        b = w * f + outcome - p
        product = (kernel @ b[:, :, None])[:, :, 0]
        alpha = b - root * np.linalg.solve(a, (root * product)[:, :, None])[:, :, 0]
        target = (kernel @ alpha[:, :, None])[:, :, 0]
        error = np.max(abs(target - f))
        if error < 1e-8:
            break
        f = f + 0.75 * (target - f)
    assert error < 1e-8, error
    mu = (cross * (outcome - p)).sum(1)
    vector = root * cross
    variance = sd**2 - (vector * np.linalg.solve(a, vector[:, :, None])[:, :, 0]).sum(1)
    assert variance.min() > -1e-8 and variance.max() < sd**2 + 1e-8
    return integrate(initial + mu, variance.clip(0)), variance


def estimate(z, donor, ask, y, eta):
    tree = cKDTree(z[donor])
    rng = np.random.default_rng(405)
    centers = {sd: location(eta[np.r_[donor, ask]], sd) for sd, _ in PARAMETERS}
    results = []
    spread = []
    for start in range(0, len(ask), 112):
        ix = ask[start : start + 112]
        distance, near = tree.query(z[ix], k=24, workers=1)
        d = (z[donor][near] - z[ix, None]) / np.maximum(distance[:, 15, None, None], 1e-8)
        gram = d @ d.swapaxes(1, 2)
        squared = (d * d).sum(2)
        sign = rng.choice([-1.0, 1.0], size=distance.shape)
        pair_sq = [
            (squared[:, :, None] + squared[:, None, :] - 2 * v).clip(0)
            for v in (gram, gram * sign[:, :, None] * sign[:, None, :])
        ]
        models = []
        var = []
        for sd, length in PARAMETERS:
            level = centers[sd]
            cross = sd**2 * np.exp(-squared / (2 * length**2))
            v = []
            s = []
            for dist in pair_sq:
                kernel = sd**2 * np.exp(-dist / (2 * length**2))
                p, variance = posterior(
                    level[near],
                    y[donor[near]],
                    kernel,
                    cross,
                    level[len(donor) + start : len(donor) + start + len(ix)],
                    sd,
                )
                v.append(p)
                s.append(variance)
            models.append(v)
            var.append(s)
        results.append(models)
        spread.append(var)
    return np.concatenate(results, axis=2), np.concatenate(spread, axis=2)


def calibrate(teacher, pred, y):
    x = pred - teacher[:, None]

    def loss(w):
        p = (teacher + x @ w).clip(1e-9, 1 - 1e-9)
        value = -np.where(y, np.log(p), np.log1p(-p)).sum() + 0.5 * (w @ w)
        return value, x.T @ ((p - y) / (p * (1 - p))) + w

    fit = minimize(
        loss,
        np.full(x.shape[1], 1 / (x.shape[1] + 1)),
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * x.shape[1],
        constraints=[dict(type="ineq", fun=lambda w: 1 - w.sum(), jac=lambda w: -np.ones(len(w)))],
        options={"ftol": 1e-10, "maxiter": 200},
    )
    assert fit.success, fit.message
    return fit.x


def run(tag, ids, y):
    t, q, z, donor, cal, fit, _, eta, source = inputs(tag, ids, y)
    dest = OUT / f"{tag}.npz"
    proto = sha256(REPORT / "protocol.json")
    if dest.exists():
        with np.load(dest) as f:
            np.testing.assert_array_equal(f["source"], source)
            assert f["protocol"].item() == proto
        return
    ask = np.r_[cal, fit, q]
    p, var = estimate(z, donor, ask, y, eta)
    a = np.arange(len(cal))
    b = np.arange(len(cal), len(cal) + len(fit))
    end = np.arange(len(cal) + len(fit), len(ask))
    base = expit(eta[ask])
    forecast = []
    coef = []
    for train in (a, b):
        arms = []
        wts = []
        for model in p.swapaxes(0, 1):
            w = calibrate(base[train], model[:, train].T, y[ask[train]])
            arms.append(base[end] + (model[:, end].T - base[end, None]) @ w)
            wts.append(w)
        forecast.append(arms)
        coef.append(wts)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        donor=ids[donor],
        calibration=ids[cal],
        readout=ids[fit],
        source=source,
        protocol=proto,
        base=base[end],
        p=forecast,
        coef=coef,
        components=p[:, :, end],
        variance=var[:, :, end],
    )
    tmp.replace(dest)
    print(tag, len(q), flush=True)


def verify():
    rng = np.random.default_rng(92)
    rows = 8
    k = 7
    sd = 1.3
    x = rng.normal(size=(rows, k + 1, 3))
    d = x[:, :, None] - x[:, None, :]
    full = sd**2 * np.exp(-(d * d).sum(3) / 2)
    orig = rng.normal(size=(rows, k + 1))
    eta = location(orig, sd)
    y = rng.integers(0, 2, (rows, k))
    a, v = posterior(eta[:, :k], y, full[:, :k, :k], full[:, k, :k], eta[:, k], sd)
    b, u = posterior(-eta[:, :k], 1 - y, full[:, :k, :k], full[:, k, :k], -eta[:, k], sd)
    np.testing.assert_allclose(a, 1 - b, atol=1e-10)
    np.testing.assert_allclose(v, u, atol=1e-10)
    c, prior = posterior(eta[:, :k], y, full[:, :k, :k], np.zeros((rows, k)), eta[:, k], sd)
    np.testing.assert_allclose(c, expit(orig[:, k]), atol=1e-11)
    np.testing.assert_allclose(prior, sd**2)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ids, y, *_ = load_booking_conformity()
    with threadpool_limits(1):
        verify()
        for tag in sys.argv[1:]:
            run(tag, ids, y)
