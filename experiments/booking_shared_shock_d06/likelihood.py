"""Marginal and whole-booking likelihoods for two shared outcomes and individual exposure."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp


@dataclass
class Design:
    group: np.ndarray
    size: np.ndarray
    passenger: np.ndarray
    booking: np.ndarray
    offset: np.ndarray


def design(group, risk, fields):
    _, group, size = np.unique(group, return_inverse=True, return_counts=True)
    mean = np.bincount(group, weights=risk) / size
    low, high = np.ones(len(size)), np.zeros(len(size))
    np.minimum.at(low, group, risk)
    np.maximum.at(high, group, risk)
    sleep, earth, mars, paid, personal, retail = fields.T
    averages = [np.bincount(group, weights=v) / size for v in (sleep, earth, paid)]
    offset = logit(risk.clip(1e-6, 1 - 1e-6))
    booking = np.column_stack(
        (np.ones(len(size)), np.log(size), 2 * mean - 1, high - low, *averages)
    )
    passenger = np.column_stack(
        (
            np.ones(len(risk)),
            offset.clip(-6, 6) / 3,
            risk - mean[group],
            sleep,
            earth,
            mars,
            paid,
            personal,
            retail,
        )
    )
    return Design(group, size, passenger, booking, offset)


def shuffle(group, risk, planet, seed):
    _, group, size = np.unique(group, return_inverse=True, return_counts=True)
    # Sorting by input position as the secondary key gives tied scores reproducible ranks.
    order = np.lexsort((np.arange(len(risk)), risk, group))
    rank = np.empty(len(group), int)
    rank[order] = np.arange(len(group)) - np.repeat(size.cumsum() - size, size)
    keys = np.column_stack(
        (size[group], rank, np.minimum((risk * 5).astype(int), 4), planet)
    )
    _, strata = np.unique(keys, axis=0, return_inverse=True)
    rng = np.random.default_rng(seed)
    result = group.copy()
    for cell in np.unique(strata[size[group] > 1]):
        ix = np.flatnonzero(strata == cell)
        result[ix] = rng.permutation(group[ix])
    np.testing.assert_array_equal(np.bincount(result), size)
    return result


def components(params, d):
    pivot = d.passenger.shape[1]
    b, gate = params[:pivot], params[pivot:].reshape(-1, 2)
    eta = d.offset + d.passenger @ b
    l = d.booking @ gate - 2.2
    mass = np.column_stack((l, np.zeros(len(l))))
    return eta, mass - logsumexp(mass, axis=1, keepdims=True)


def observed(d, y, joint):
    group = d.group if joint else np.arange(len(y))
    point = np.bincount(group, weights=y)
    return group, np.column_stack((point == 0, point == np.bincount(group)))


def evaluate(params, d, y, structure, joint):
    group, allowed = structure
    eta, log_weights = components(params, d)
    log_model = log_weights if joint else log_weights[d.group]
    log_individual = -np.logaddexp(0, (1 - 2 * y) * eta)
    log_likelihood = np.column_stack(
        (np.where(allowed, 0.0, -np.inf), np.bincount(group, weights=log_individual))
    )
    log_mix = log_model + log_likelihood
    log_prob = logsumexp(log_mix, axis=1)
    post = np.exp(log_mix - log_prob[:, None])
    gate_gradient = (np.exp(log_model) - post)[:, :2]
    theta_gradient = d.passenger.T @ ((expit(eta) - y) * post[group, 2])
    gate_x = d.booking if joint else d.booking[d.group]
    grad = np.r_[theta_gradient, (gate_x.T @ gate_gradient).ravel()]
    return -log_prob.sum() + 5 * params @ params, grad + 10 * params


def fit(d, y, joint):
    structure = observed(d, y, joint)
    initial = np.zeros(d.passenger.shape[1] + 2 * d.booking.shape[1])
    result = minimize(
        evaluate,
        initial,
        args=(d, y, structure, joint),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-12, maxiter=300),
    )
    assert result.success, result.message
    return result.x


def predict(params, d):
    eta, log_w = components(params, d)
    w = np.exp(log_w[d.group])
    return w[:, 1] + w[:, 2] * expit(eta)


def group_losses(params, d, y):
    group, allowed = observed(d, y, True)
    eta, log_w = components(params, d)
    ll = -np.logaddexp(0, (1 - 2 * y) * eta)
    joint = logsumexp(
        log_w
        + np.column_stack(
            (np.where(allowed, 0.0, -np.inf), np.bincount(group, weights=ll))
        ),
        axis=1,
    )
    p = predict(params, d)
    indep = np.bincount(group, weights=np.log(np.where(y, p, 1 - p)))
    return -np.column_stack((joint, indep))


def check():
    from itertools import product
    from scipy.optimize import check_grad

    rng = np.random.default_rng(147)
    d = design([0, 0, 0], np.array([0.15, 0.42, 0.73]), rng.random((3, 6)))
    params = rng.normal(0, 0.15, d.passenger.shape[1] + 2 * d.booking.shape[1])
    labels = np.array(list(product((0, 1), repeat=3)), dtype=float)
    probs = np.exp(-np.stack([group_losses(params, d, y)[0] for y in labels]))
    np.testing.assert_allclose(probs.sum(0), 1, atol=1e-12)
    np.testing.assert_allclose(probs.T @ labels, [predict(params, d)] * 2, atol=1e-12)
    for y in labels[[0, 3, 7]]:
        for joint in (False, True):
            args = (d, y, observed(d, y, joint), joint)
            err = check_grad(
                lambda v: evaluate(v, *args)[0], lambda v: evaluate(v, *args)[1], params
            )
            assert err < 3e-6, err
