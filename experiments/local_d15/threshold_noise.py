"""Convolve a bounded uniform threshold with logistic noise in both probit populations."""

import json
import numpy as np
from scipy.special import expit, log_expit, ndtr
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from experiments.local_d15 import registration_boost as rb
from experiments.local_d15.registration_boost import jp, cv, lin, NPAID

PROTOCOL = "9da27422"
NAMES = ("u90", "u50", "paid", "nonpayer", "u99", "logistic")
LEVELS = (0.9, 0.5, 0.99, 0.0)


def link(x, v):
    s = np.sqrt(3 * (1 - v)) / np.pi
    if not v:
        return log_expit(x / s), expit(-x / s) / s
    h = np.sqrt(3 * v)
    # softplus(a) - softplus(b) = log(1 + sigmoid(b) * expm1(a-b)).
    # The far lower tail uses the limiting derivative before exponentiation underflows.
    b = (x - h) / s
    u = log_expit(b) + np.log(np.expm1(2 * h / s))
    norm = np.log(2 * h / s)
    z = np.maximum(u, -35.0)
    value = np.log(np.logaddexp(0, z))
    return np.where(u < -35, u, value) - norm, expit(-b) * np.exp(log_expit(z) - value) / s


def loss(theta, D, y, v):
    X, Z, U = D
    d = X.shape[1]
    sign = 2.0 * y - 1
    index = X @ theta[:d]
    value, coef = link(sign * index, v)
    if Z is None:
        slope = X.T @ (sign * coef)
    else:
        g = U + Z @ theta[d:-1]
        high, t = link(sign * (index + 3 * theta[-1]), v)
        b = high + log_expit(g)
        value = np.logaddexp(value + log_expit(-g), b)
        r = np.exp(b - value)
        upper = sign * r * t
        slope = np.r_[X.T @ (sign * (1 - r) * coef + upper), Z.T @ (r - expit(g)), 3 * upper.sum()]
    return 0.5 * theta @ theta - value.sum(), theta - slope


def prob(theta, D, v):
    X, Z, U = D
    d = X.shape[1]
    a = X @ theta[:d]

    def cdf(x):
        return ndtr(x) if v is None else np.exp(link(x, v)[0])

    low = cdf(a)
    if Z is None:
        return low
    w = expit(U + Z @ theta[d:-1])
    return (1 - w) * low + w * cdf(a + 3 * theta[-1])


def models(t, q, y, arrays, paid):
    A, B, R, S, Z, V = arrays
    if paid:
        init = np.concatenate(lin.coefficients(t, jp.EMPTY, arrays, y, jp.EMPTY, "separate"))

        def data(i):
            return np.c_[A[i], R[i]], Z[i], V[i]

        bounds = [(None, None)] * len(init)
        neg, pos = (None, 0), (0, None)
        bounds[A.shape[1] - 5 : A.shape[1]] = [neg, pos, pos, neg, neg]
        bounds[-1] = pos
    else:
        init = np.concatenate(jp.independent(B[t], S[t], y))

        def data(i):
            return np.c_[B[i], S[i]], None, None

        bounds = None
    train, test = data(t), data(q)
    values = [prob(init, test, None)]
    for v in LEVELS:
        opt = minimize(
            loss,
            init,
            args=(train, y, v),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options=dict(maxiter=1500, maxcor=25, ftol=1e-11),
        )
        assert opt.success, opt.message
        values.append(prob(opt.x, test, v))
    return values


def panel(_, idx, arrays, f, labels, g):
    out = np.full((len(NAMES) + 1, len(idx)), np.nan)
    for k in np.unique(f):
        for offset, part in ((0, idx[:NPAID]), (NPAID, idx[NPAID:])):
            t = np.flatnonzero(f[part] != k)
            q = np.flatnonzero(f[part] == k)
            assert not np.intersect1d(g[part[t]], g[: len(labels)][f == k]).size
            p, a, b, c, d = models(t, q, labels[part[t]], arrays, offset == 0)
            out[:, q + offset] = np.stack([a, b, a if not offset else p, a if offset else p, c, d, p])
    return out


def run():
    hashes, stats, detail, passed = rb.evaluate(panel, NAMES)
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        stats=stats,
        native=detail,
        advance=bool(passed),
        limits="Development labels informed the shape comparison. The noise fractions were fixed before fitting.",
    )
    (cv.REPORT / "threshold_noise.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
