"""Fit a latent shift process jointly with fare-state and transport coefficients."""

import json
import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import state_sequence as sq
from experiments.local_d14.state_sequence import up, ps, REPORT, NODES, PRIOR

ARMS = ("joint", "independent", "position")


def design(x, g):
    rows, raw = ps.design(x, g)
    a = list(sq.state_position.designs(x, rows, raw))[1]
    arrays = sq.expand(a, sq.contrasts(x, g, rows)[0])
    loc = x.iloc[rows]
    u = (loc.CabinNumber.fillna(0).to_numpy() - 165) / 60
    mask = (loc.Deck + loc.Side).eq("CS").fillna(False).to_numpy(bool)
    z = mask * np.exp(-0.5 * u * u)
    basis = np.c_[2 * z, u * z, (u * u - 1) * z]
    X, Z, U, Q = arrays
    k, seq = sq.tables(x, g, rows)
    order, gap = seq[0]
    missing = np.setdiff1d(np.arange(len(rows)), k)
    sequence = (np.r_[k[order], missing], np.r_[gap, np.full(len(missing), np.inf)])
    return rows, arrays, (np.c_[X, basis], Z, U, Q), sequence


def compress(seq, t):
    # Integrate out silent positions. Products of adjacent persistences preserve the kernel.
    order, gap = seq
    keep = np.isin(order, t)
    h = np.flatnonzero(keep)
    assert h.size == len(t)
    widths = np.r_[np.inf, np.add.reduceat(np.r_[gap[1:], 0.0], h)[:-1]]
    return order[h], widths


@njit
def messages(emit, stick, prior):
    n, k = emit.shape
    left = np.empty_like(emit)
    prev = prior.copy()
    score = 0.0
    for i in range(n):
        scale = 0.0
        for j in range(k):
            left[i, j] = stick[i] * prev[j] + (1 - stick[i]) * prior[j]
            prev[j] = left[i, j] * emit[i, j]
            scale += prev[j]
        score += np.log(scale)
        for j in range(k):
            prev[j] /= scale
    prev = prior.copy()
    for i in range(n - 1, -1, -1):
        s = 0.0 if i == n - 1 else stick[i + 1]
        scale = weight = 0.0
        for j in range(k):
            now = s * prev[j] + (1 - s) * prior[j]
            left[i, j] *= now / prior[j]
            weight += left[i, j] * emit[i, j]
            prev[j] = now * emit[i, j]
            scale += prev[j]
        for j in range(k):
            prev[j] /= scale
            left[i, j] /= weight
    return score, left


@njit
def derivatives(a, b, gate, stick, prior, sign):
    emit = np.empty_like(gate)
    for i in range(len(a)):
        for j in range(len(prior)):
            w = gate[i, j]
            emit[i, j] = (1 - w) * a[i] + w * b[i]
    ds = np.zeros(len(a))
    dg = np.zeros(len(a))
    gap = ll = 0.0
    for s in stick:
        val, m = messages(emit, s, prior)
        ll += val
        for i in range(len(a)):
            lo = hi = grad = 0.0
            for j in range(len(prior)):
                w = gate[i, j]
                lo += m[i, j] * (1 - w)
                hi += m[i, j] * w
                grad += m[i, j] * w * (1 - w)
            below = a[i] * (1 - a[i]) * lo
            above = b[i] * (1 - b[i]) * hi
            ds[i] += below + above
            dg[i] += grad * (b[i] - a[i])
            gap += above * sign[i]
    return ll, ds, dg, gap


def objective(beta, X, Z, offset, sign, stick):
    d = X.shape[1]
    score = X @ beta[:d]
    gate = offset + Z @ beta[d:-1]
    w = expit(gate[:, None] + 3 * NODES)
    a = expit(sign * score)
    b = expit(sign * (score + 3 * beta[-1]))
    ll, ds, dg, db = derivatives(a, b, w, stick, PRIOR, sign)
    grad = np.r_[X.T @ (sign * ds), Z.T @ dg, 3 * db]
    return 0.5 * beta @ beta - ll / len(stick), beta - grad / len(stick)


def fitdata(arrays, seq, t, labels):
    r, space = compress(seq, t)
    loc = np.searchsorted(t, r)
    np.testing.assert_array_equal(t[loc], r)
    X, Z, U, Q = arrays
    return X[r], Z[r], U[r] + Q[r], 2.0 * labels[loc] - 1, np.exp(-space[None, :] / np.array([[5.0], [50.0]]))


def fit(init, args):
    opt = minimize(
        objective,
        init,
        args=args,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] * (len(init) - 1) + [(0, None)],
        options=dict(ftol=1e-10, maxiter=1500, maxcor=25),
    )
    assert opt.success, opt.message
    return opt.x


def forecast(beta, arrays, seq, t, q, labels):
    X, Z, U, Q = arrays
    score = X @ beta[: X.shape[1]]
    gate = U + Q + Z @ beta[X.shape[1] : -1]
    w = expit(gate[:, None] + 3 * NODES)
    a = expit(score)
    b = expit(score + 3 * beta[-1])
    pred = (1 - w) * a[:, None] + w * b[:, None]
    likelihood = np.ones_like(pred)
    likelihood[t] = np.where(labels[:, None], pred[t], 1 - pred[t])
    assert (likelihood[q] == 1).all()
    return np.mean([sq.posterior(seq, likelihood, pred, r)[q] for r in (5.0, 50.0)], axis=0)


def trial(old, new, seq, t, q, labels):
    table = np.arange(len(old[0])), (seq,)

    def separate(arr):
        return sq.predict(table, arr, t, q, labels, "conditional")[1]

    args = fitdata(new, seq, t, labels)
    init = ps.coefficients(new, t, labels, "conditional")[0]
    joint = fit(init, args)
    ind = fit(init, (*args[:-1], np.zeros_like(args[-1][:1])))
    pred = [forecast(b, new, seq, t, q, labels) for b in (joint, ind)]
    return np.stack([separate(old), *pred, separate(new)]), np.array([joint[-1], ind[-1]]) * 3


def run():
    x, y, g, ids, base = sq.age_transfer.inputs()
    rows, old, new, seq = design(x, g)
    i = rows[rows < len(y)]
    ref = json.loads((REPORT / "state_decks.json").read_text())
    native, parts, totals, gaps, matched = [], [], [], [], []
    for key, p in zip(up.PANELS, base, strict=True):
        f = ps.late_transfer.inputs(key, ids, g, len(y))[0][i]
        out = np.full((1 + len(ARMS), len(i)), np.nan)
        for fold in np.unique(f):
            t, q = np.where(f != fold)[0], np.where(f == fold)[0]
            assert not np.intersect1d(g[i[t]], g[i[q]]).size
            out[:, q], gap = trial(old, new, seq, t, q, y[i[t]])
            gaps.append(gap.round(4).tolist())
        assert np.isfinite(out).all()
        correct = ((out >= 0.5) == y[i]).sum(1)
        assert correct[0] == ref["correct"][ref["panels"].index(key)][1]
        totals.append(correct.tolist())
        native.append((out[0], out[1:]))
        matched.append((out[2], out[[1]]))
        pred = np.tile(p, (len(ARMS), 1))
        pred[:, i] = 0.75 * p[i] + 0.25 * out[1:]
        parts.append((p, pred))
        print(key, correct, flush=True)
    stand, _ = ps.sleep_propensity.assess(y[i], g[i], native, ARMS)
    check, _ = ps.sleep_propensity.assess(y[i], g[i], matched, ("joint",))
    full, ok = ps.sleep_propensity.assess(y, g, parts, ARMS)
    d = dict(
        protocol="20623076",
        panels=up.PANELS,
        order=["mean", "lower", "upper"],
        correct_order=["state_decks", *ARMS],
        correct=totals,
        native=stand,
        vs_independent=check,
        gaps_joint_independent=gaps,
        full=full,
        advance=bool(ok and all(stand["joint"][metric][0] > 0 for metric in ("net", "log_gain"))),
        limits="Selected geometry after inspecting development outcomes. Splits reuse the same labels.",
    )
    (REPORT / "joint_sequence.json").write_text(json.dumps(d, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
