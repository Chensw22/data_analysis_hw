"""Fit cross-booking latent first-name effects while preserving binary marginal probabilities."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits
from experiments.name_residual_copula_d05.run import names, calibrate
from experiments.receipt_heterogeneity_d05.evaluate import odds
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256

OUT = ART / "crossfit_name_effect_d05"
REPORT = ROOT / "reports" / OUT.name
nodes, weights = np.polynomial.legendre.leggauss(9)
PRIORS = ((np.array([-1.0, 1.0]), np.full(2, 0.5)), (nodes, weights / 2))
PENALTY = np.array([2.0, 10.0, 10.0, 10.0, 10.0, 10.0])


def scores(tag, ids, t, q):
    train = ART / "tabicl_support_prevalence_d04" / f"{tag}_teacher.npz"
    ask = ART / "hypothetical_difficulty_d05" / f"{tag}_teachers.npz"
    with np.load(train) as a, np.load(ask) as b:
        np.testing.assert_array_equal(a["train"], ids[t])
        np.testing.assert_array_equal(a["support"], ids[t])
        np.testing.assert_array_equal(b["ids"], ids[q])
        np.testing.assert_array_equal(b["q"], q)
        assert b["source"].item() == sha256(train)
        assert np.unique(a["inner"]).size == 3
        p = np.r_[a["scores"], b["p"].mean(axis=0)]
    return p, np.array([sha256(train), sha256(ask)])


def design(p, home, sleep, paid):
    return np.column_stack(
        [np.ones(len(p)), np.clip(odds(p) / 2, -2, 2), home == 1, home == 2, sleep == "True", paid]
    )


def strength(p, x, beta):
    return np.minimum(p, 1 - p) * np.tanh(x @ beta)


def group_sum(a, group, n):
    return np.stack([np.bincount(group, weights=col, minlength=n) for col in a.T], axis=1)


def fit_effect(p, x, y, name, prior):
    z, weight = prior
    _, group, count = np.unique(name, return_inverse=True, return_counts=True)
    use = count[group] > 1
    p, x, y = p[use], x[use], y[use]
    _, group = np.unique(group[use], return_inverse=True)
    n = group.max() + 1
    bound = np.minimum(p, 1 - p)
    observed = np.where(y, p, 1 - p)
    sign = np.where(y, 1.0, -1.0)

    def obj(beta):
        shape = np.tanh(x @ beta)
        d = bound * shape
        prob = (observed[:, None] + (sign * d)[:, None] * z).clip(1e-15)
        log_mass = group_sum(np.log(prob), group, n) + np.log(weight)
        posterior = softmax(log_mass, axis=1)
        slope = ((posterior[group] * z) / prob).sum(1) * sign * bound * (1 - shape**2)
        return (
            -logsumexp(log_mass, axis=1).sum() + 0.5 * PENALTY @ (beta * beta),
            -(x.T @ slope) + PENALTY * beta,
        )

    guesses = np.zeros((2, x.shape[1]))
    guesses[0, 0] = 0.7
    guesses[1, :2] = [0.2, 0.7]
    solutions = [minimize(obj, b, jac=True, method="L-BFGS-B", options=dict(ftol=1e-12)) for b in guesses]
    assert all(s.success for s in solutions), [s.message for s in solutions]
    return min(solutions, key=lambda s: s.fun).x


def validate():
    z, w = PRIORS[0]
    p = np.array([0.2, 0.5, 0.8])
    d = np.array([0.1, -0.25, 0.15])
    conditional = p[:, None] + d[:, None] * z
    np.testing.assert_allclose(conditional @ w, p)
    for y in (0, 1):
        lik = conditional[0] if y else 1 - conditional[0]
        posterior = lik * w / (lik @ w)
        got = conditional[1] @ posterior
        expected = p[1] + (1 if y else -1) * d[0] * d[1] / (p[0] if y else 1 - p[0])
        np.testing.assert_allclose(got, expected)
    for z, w in PRIORS:
        np.testing.assert_allclose(np.sum(z * w), 0, atol=1e-16)
        np.testing.assert_allclose(w.sum(), 1.0)
    # The analytic sign of a changing donor likelihood is checked near both probability boundaries.
    for p, y in ((0.03, 1), (0.97, 0)):
        b = np.array([0.7])

        def test(v):
            a = p + min(p, 1 - p) * np.tanh(v) * z
            return np.log(a if y else 1 - a)

        prob = np.exp(test(b))
        exact = (2 * y - 1) * min(p, 1 - p) * (1 - np.tanh(b) ** 2) * z / prob
        np.testing.assert_allclose((test(b + 1e-6) - test(b - 1e-6)) / (2e-6), exact, atol=1e-8)


def infer(p, home, sleep, paid, first, y, bank, order, qpos, prior, names_total):
    z, w = prior
    # p/x/name use local positions in the train+query table; labels only exist for train.
    maps = []
    held = []
    for i in (0, 1):
        own, other = bank[i], bank[1 - i]
        train, donor = own[order[i]], other[order[1 - i]]
        both = np.r_[donor, qpos]
        own_p, other_p = calibrate(p[train], y[train], home[train], p[both], home[both])
        train_x = design(own_p, home[train], sleep[train], paid[train])
        other_x = design(other_p, home[both], sleep[both], paid[both])
        beta = fit_effect(own_p, train_x, y[train], first[own], prior)
        maps.append(beta)
        held.append((other, donor, other_p, other_x))
    # Orient signs on all named training passengers (no target outcome or held query used).
    ref = np.r_[*bank]
    design_ref = design(p[ref], home[ref], sleep[ref], paid[ref])
    if np.dot(np.tanh(design_ref @ maps[0]), np.tanh(design_ref @ maps[1])) < 0:
        maps[1] = -maps[1]
    likelihood = np.zeros((names_total, len(z)))
    query_margins, query_slopes = [], []
    for beta, (slots, donors, other_p, other_x) in zip(maps, held, strict=True):
        n = len(donors)
        slope = strength(other_p, other_x, beta)
        arm = other_p[:n, None] + slope[:n, None] * z
        observed = np.where(y[donors, None], arm, 1 - arm).clip(1e-15)
        likelihood += group_sum(np.log(observed), first[slots], names_total)
        query_margins.append(other_p[n:])
        query_slopes.append(slope[n:])
    marginal = np.mean(query_margins, axis=0)
    mean_z = softmax(likelihood + np.log(w), axis=1) @ z
    name = first[qpos]
    covered = np.isin(name, first[ref])
    prediction = marginal.copy()
    prediction[covered] += np.mean(query_slopes, axis=0)[covered] * mean_z[name[covered]]
    assert np.all((prediction > 0) & (prediction < 1))
    return [marginal, prediction], maps


def run(tag, ids, y, t, q, data):
    g, home, keys, sleep, paid = data
    first = keys[:, 0]
    assert not np.intersect1d(g[t], g[q]).size
    p, sources = scores(tag, ids, t, q)
    dest = OUT / f"{tag}.npz"
    protocol = sha256(REPORT / "protocol.json")
    if dest.exists():
        with np.load(dest) as z:
            np.testing.assert_array_equal(z["source"], sources)
            assert z["protocol"].item() == protocol
        return
    seq = np.r_[t, q]
    target = y[t].astype(int)
    qpos = np.arange(len(t), len(seq))
    named = np.flatnonzero(first[t] >= 0)
    assert len(np.unique(np.c_[g[t[named]], first[t[named]]], axis=0)) == len(named)
    results = []
    coefficients = []
    extra = {}
    for replicate, seed in enumerate((972, 2917)):
        rng = np.random.default_rng(seed)
        groups = rng.permutation(np.unique(g[t[named]]))
        bank = [named[np.isin(g[t[named]], part)] for part in np.array_split(groups, 2)]
        orders = []
        for i, b in enumerate(bank):
            val = p[b]
            strata = pd.DataFrame(
                dict(
                    home=home[t[b]],
                    sleep=sleep[t[b]],
                    paid=paid[t[b]],
                    bin=np.digitize(val, np.quantile(val, [0.2, 0.4, 0.6, 0.8])),
                )
            )
            shuffled = np.arange(len(b))
            for members in strata.groupby(list(strata), sort=True).indices.values():
                shuffled[members] = rng.permutation(members)
            orders.append(shuffled)
            extra[f"bank{replicate}_{i}"] = b
            extra[f"shuffle{replicate}_{i}"] = shuffled
        arm = []
        coefs = []
        for order in ([np.arange(len(b)) for b in bank], orders):
            items = [
                infer(
                    p,
                    home[seq],
                    sleep[seq],
                    paid[seq],
                    first[seq],
                    target,
                    bank,
                    order,
                    qpos,
                    prior,
                    first.max() + 1,
                )
                for prior in PRIORS
            ]
            arm.append([it[0] for it in items])
            coefs.append([it[1] for it in items])
        results.append(arm)
        coefficients.append(coefs)
    counts = np.bincount(first[t[named]], minlength=first.max() + 1)
    coverage = np.where(first[q] >= 0, counts[first[q].clip(0)], 0)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        labels=target,
        ids=ids[q],
        p=results,
        coef=coefficients,
        coverage=coverage,
        protocol=protocol,
        source=sources,
        **extra,
    )
    tmp.replace(dest)
    print(tag, int((coverage > 0).sum()), flush=True)


if __name__ == "__main__":
    validate()
    ids, y, *_ = load_booking_conformity()
    OUT.mkdir(exist_ok=True)
    data = names(ids)
    with threadpool_limits(1):
        for tag in sys.argv[1:]:
            with np.load(ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz") as z:
                run(tag, ids, y, z["train"], z["q"], data)
