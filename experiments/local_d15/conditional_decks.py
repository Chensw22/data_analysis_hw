"""Predict a missing deck using conditional refreshes of two latent deck assignments."""

import json
import numpy as np
from numba import njit
from scipy.special import softmax
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from experiments.local_d15 import rounded_rank as rr, track_density as td

PROTOCOL = "544036a8"
NAMES = ("joint", "original", "independent", "same")
A, B = np.indices((3, 3)).reshape(2, 9)
BASES = (np.eye(9), np.zeros((0, 9)), np.vstack((np.eye(3)[A].T, np.eye(3)[B].T)), (A == B)[None, :])


def generator(pi):
    # State (a,b) redraws a conditional on b, or b conditional on a, at unit rate each.
    t = pi.reshape(3, 3)
    u = (A[:, None] == A) * pi / t.sum(1)[A, None]
    v = (B[:, None] == B) * pi / t.sum(0)[B, None]
    return u + v - 2 * np.eye(9)


def spectrum(pi):
    root = np.sqrt(pi)
    eig, vec = np.linalg.eigh(generator(pi) * root[:, None] / root)
    eig[-1] = 0.0
    return eig, vec / root[:, None], vec.T * root


@njit
def scan(prior, emit, decay, left, right):
    # Spectral action on row distributions. Store the predictive mass before each emission.
    pred = np.empty_like(emit)
    state = prior.copy()
    tmp = np.zeros(9)
    ll = 0.0
    for i in range(len(emit)):
        for j in range(9):
            d = 0.0
            for k in range(9):
                d += state[k] * left[k, j]
            tmp[j] = d * decay[i, j]
        total = 0.0
        for j in range(9):
            s = 0.0
            for k in range(9):
                s += tmp[k] * right[k, j]
            pred[i, j] = s
            state[j] = s * emit[i, j]
            total += state[j]
        ll += np.log(total)
        for j in range(9):
            state[j] /= total
    return ll, pred


def evaluate(pi, obs, gap, predict=False):
    eig, left, right = spectrum(pi)
    factor = np.exp(gap[:, None] * eig)
    ll, msg = scan(pi, obs, factor, left, right)
    if not predict:
        return ll
    backward = np.vstack([np.ones(9), factor[:0:-1]])
    reverse, r = scan(pi, obs[::-1].copy(), backward, left, right)
    np.testing.assert_allclose(ll, reverse, atol=1e-8, rtol=0)
    cavity = msg * r[::-1] / pi
    return cavity / cavity.sum(1, keepdims=True)


def fit(base, cols, obs, gap):
    start = np.log(base)

    def objective(b):
        pi = softmax(start + b @ cols)
        return 0.5 * b @ b - evaluate(pi, obs, gap)

    if not len(cols):
        return base
    zero = np.zeros(len(cols))
    opt = minimize(objective, zero, method="L-BFGS-B", options=dict(ftol=1e-10, eps=1e-5, maxls=40))
    assert opt.success and opt.fun <= objective(zero) + 1.0e-7, opt.message
    return softmax(start + opt.x @ cols)


def ordered(L, width):
    o = np.argsort(L, kind="stable")
    return o, np.r_[0.0, np.diff(L[o]) / width]


def emission(w, obs):
    return (1.0 - w[:, None]) * obs[:, A] + w[:, None] * obs[:, B]


def forecast(t, q, L, y, u, r):
    prior, cfg, w, obs = rr.fit(t, L, y, u, r)
    base = np.outer(prior, prior).ravel()
    known = emission(w[t], obs)
    full = np.ones((len(L), 9))
    full[t] = known
    j, steps = ordered(L[t], cfg["width"])
    o, dist = ordered(L, cfg["width"])
    ix = np.argsort(o)[q]
    predictions = []
    readout = (1.0 - cfg["error"]) * np.eye(3) + cfg["error"] * prior
    for cols in BASES:
        pi = fit(base, cols, known[j], steps)
        p = evaluate(pi, full[o], dist, True)[ix].reshape(-1, 3, 3)
        a = w[q, None]
        predictions.append(((1 - a) * p.sum(2) + a * p.sum(1)) @ readout)
    original = rr.predict(L[t], L[q, None], w[np.r_[t, q]], obs, prior, cfg)[:, 0]
    np.testing.assert_allclose(predictions[1], original, rtol=0, atol=1.0e-10)
    np.testing.assert_allclose(np.sum(predictions, axis=2), 1.0, atol=1.0e-10, rtol=0)
    assert np.min(predictions) > 0
    return np.stack(predictions)


def run():
    old = json.loads((rr.REPORT / "track_density.json").read_text())["stats"]
    stats = {"random": {}, "block": {}}
    results = {key: [] for key in stats}
    labels = []
    for h, _, g, f, L, _, u, r, y in rr.visible():
        name = rr.dp.ps.ap.HOME[h]
        labels.append(y)
        for key, fold in (("random", f), ("block", (g // 128) % 5)):
            out = np.full((len(NAMES), len(f), 3), np.nan)
            for k in range(5):
                t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
                assert not np.intersect1d(g[t], g[q]).size
                out[:, q] = forecast(t, q, L, y[t], u, r)
                print(key, name, k, flush=True)
            assert np.isfinite(out).all()
            results[key].append(out)
            stats[key][name] = td.metrics(y, out)
            for field in ("correct", "log_likelihood"):
                np.testing.assert_allclose(
                    stats[key][name][field][1], old[key][name][field][1], atol=0.01, rtol=0
                )
    ok = True
    for key in stats:
        s = td.metrics(np.concatenate(labels), np.concatenate(results[key], axis=1))
        stats[key]["all"] = s
        print(key, s, flush=True)
        ok &= (
            s["correct"][0] > s["correct"][1]
            and s["brier_reduction"][0] > 0
            and s["log_gain"][0] > max(0, s["log_gain"][2])
        )
    report = dict(
        protocol=PROTOCOL,
        methods=NAMES,
        stats=stats,
        advance=bool(ok),
        limits="Deck masking only. The same visible bookings are used in both partitions. No transport labels.",
    )
    (rr.REPORT / "conditional_decks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
