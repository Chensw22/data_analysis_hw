"""Share a position curve with nonpayers while learning two monotone spending responses."""

import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, log_expit, expit, logit, ndtr
from threadpoolctl import threadpool_limits
from experiments.local_d14 import deck_regional as dr
from experiments.local_d14.roster_contrasts import FEES
from experiments.local_d15 import curve as cv

ARMS = ("shared", "separate", "one_state", "free", "logistic")


def registration(x, g):
    assert "Transported" not in x
    deck = x.Deck.fillna("?").to_numpy()
    right = x.Side.eq("S").fillna(False).to_numpy(float)
    u = (x.CabinNumber.fillna(0).to_numpy(float) - 950) / 150
    bump = right * np.isin(deck, ["F", "G"]) * np.exp(-0.5 * u**2)
    space = bump[:, None] * np.c_[np.full(len(g), 2.0), u, u * u - 1, np.where(deck == "F", 1.0, -1.0)]
    a = x.Age.fillna(29).to_numpy(float)
    size = np.bincount(g)[g]
    route = x.Destination.fillna("?").to_numpy()
    awake = x.CryoSleep.eq("False").fillna(False).to_numpy(float)
    peer = x.CryoSleep.eq("True").fillna(False).to_numpy(float)
    more = np.bincount(g, weights=peer)[g] - peer
    age = np.eye(7)[np.digitize(a, [1, 5, 13, 18, 25, 45])]
    reg = np.c_[
        np.full(len(g), 2.0),
        0.34 * age,
        0.15 * (a - 29) / 15,
        0.36 * (route == "TRAPPIST-1e"),
        0.34 * (route == "PSO J318.5-22"),
        0.4 * (deck[:, None] == np.array(list("DEFG"))),
        0.2 * right,
        0.27 * np.log(size),
        0.3 * (size > 1),
        0.2 * more,
    ]
    return reg, space, age, awake


def design(x, g, ids):
    assert "Transported" not in x
    record = json.loads((dr.REPORT / "deck_regional.json").read_text())
    assert dr.sha256(dr.PATH) == record["sha256"]
    with np.load(dr.PATH) as z:
        cv.equal(z["ids"], ids)
        prior, post = z["columns"].T ** 2
    cell = cv.at.profiles(x, g)[0]
    i = np.flatnonzero(np.isfinite(post))
    j = np.flatnonzero(cell == 4)
    assert (cell[i] < 3).all()
    fees = x[FEES].to_numpy(float)[i] / 1000
    assert np.all(fees.sum(axis=1) > 0)
    reg, space, age, awake = registration(x, g)
    paid = np.c_[reg[i], 0.6 * (cell[i] == 2), 3 * fees]
    unpaid = np.c_[reg[j], 0.55 * awake[j], 0.3 * age[j] * awake[j, None], 0.25 * x.Age.isna().to_numpy()[j]]
    v = logit(post[i].clip(1e-6, 1 - 1e-6))
    plain = logit(prior[i].clip(1e-6, 1 - 1e-6))
    gate = np.c_[0.7 * reg[i], 0.7 * (cell[i] == 2), 0.3 * plain, 0.3 * (v - plain)]
    return i, j, (paid, unpaid, space[i], space[j], gate, v)


def response(s, logistic):
    if logistic:
        return log_expit(1.65 * s), 1.65 * expit(-1.65 * s)
    ll = log_ndtr(s)
    return ll, np.exp(-0.5 * s * s - 0.5 * np.log(2 * np.pi) - ll)


def loss(theta, cuts, train, y, u, mode, grouped=None, variance=None):
    A, B, R, S, Z, v = train
    b, c, d, e, h = np.split(theta, cuts)
    sigmoid = mode == "logistic"
    eta = A @ b + R @ d
    gate = v + Z @ e
    sign = 2.0 * y - 1.0
    if variance is not None:
        sign /= np.sqrt(1 + h[1] * variance)
    L, D = response(sign * eta, sigmoid)
    if mode == "one_state":
        value = L
        slope = sign * D
        high = np.zeros_like(slope)
        delta = np.zeros_like(slope)
    else:
        H, G = response(sign * (eta + 3 * h[0]), sigmoid)
        low = L + log_expit(-gate)
        high_log = H + log_expit(gate)
        value = np.logaddexp(low, high_log)
        w = np.exp(high_log - value)
        high = sign * w * G
        slope = sign * (1 - w) * D + high
        delta = w - expit(gate)
    if grouped is not None:
        # Last rows correspond to equally weighted possible bills for each person.
        start, points = grouped
        ll = value[start:].reshape(-1, points)
        peak = ll.max(1)
        weights = np.exp(ll - peak[:, None])
        sums = weights.sum(1)
        value = np.r_[value[:start], peak + np.log(sums / points)]
        # Derivative of log(mean(exp(ll))) w.r.t. each scenario's log probability.
        scale = (weights / sums[:, None]).ravel()
        for vector in (slope, high, delta):
            vector[start:] *= scale
    other = 2.0 * u - 1.0
    lp, grad = response(other * (B @ c + S @ d), sigmoid)
    turn = grad * other
    g = np.r_[A.T @ slope, B.T @ turn, R.T @ slope + S.T @ turn, Z.T @ delta, 3 * high.sum()]
    if variance is not None:
        scale = -0.5 * variance / (1 + h[1] * variance)
        g = np.r_[g, scale @ (slope * eta + 3 * h[0] * high)]
    return 0.5 * theta @ theta - value.sum() - lp.sum(), theta - g


def coefficients(t, v, arrays, labels, other, mode, *, initial=None, grouped=None, variance=None):
    A, B, R, S, Z, V = arrays
    if mode == "separate":
        v = v[:0]
        other = other[:0]
    D = (A[t], B[v], R[t], S[v], Z[t], V[t])
    cuts = np.cumsum([m.shape[1] for m in (A, B, R, Z)])
    init = np.zeros(cuts[-1] + 1)
    init[0] = -0.5
    init[cuts[0] - 5 : cuts[0]] = [-0.6, 0.25, 0.25, -1, -1]
    bounds = [(None, None)] * len(init)
    if mode != "free":
        bounds[cuts[0] - 5 : cuts[0]] = [(None, 0), (0, None), (0, None), (None, 0), (None, 0)]
    bounds[-1] = (0, None)
    if mode != "one_state":
        init[-1] = 1.0
    if initial is not None:
        assert mode == "separate"
        b, d, e, h = initial
        init = np.r_[b, np.zeros(B.shape[1]), d, e, h]
    if variance is not None:
        assert mode == "separate"
        init = np.r_[init, 0.0]
        bounds.append((0, None))
        variance = variance[t]
    opt = minimize(
        loss,
        init,
        args=(cuts, D, labels, other, mode, grouped, variance),
        jac=True,
        bounds=bounds,
        method="L-BFGS-B",
        options=dict(maxiter=1500, ftol=1e-11, maxcor=25),
    )
    assert opt.success, opt.message
    b, _, d, e, h = np.split(opt.x, cuts)
    return b, d, e, h


def components(t, q, v, arrays, labels, other, mode):
    A, _, R, _, Z, V = arrays
    b, d, e, h = coefficients(t, v, arrays, labels, other, mode)
    s = A[q] @ b + R[q] @ d
    w = expit(V[q] + Z[q] @ e)
    link = (lambda z: expit(1.65 * z)) if mode == "logistic" else ndtr
    coeff = np.r_[3 * b[-5:], 3 * h[0], d]
    return link(s), link(s + 3 * h[0]), w, coeff


def fit(t, q, v, arrays, labels, other, mode):
    a, b, w, coeff = components(t, q, v, arrays, labels, other, mode)
    out = (1 - w) * a + w * b
    return out.clip(1e-9, 1 - 1e-9), coeff


def panel(y, g, f, i, j, arrays):
    out = np.full((len(ARMS), len(i)), np.nan)
    params = []
    for k in np.unique(f):
        t, q = np.where(f[i] != k)[0], np.where(f[i] == k)[0]
        v = np.where(f[j] != k)[0]
        assert not np.intersect1d(g[i[q]], g[np.r_[i[t], j[v]]]).size
        for a, name in enumerate(ARMS):
            out[a, q], b = fit(t, q, v, arrays, y[i[t]], y[j[v]], name)
            if a == 0:
                params.append(b)
    assert np.isfinite(out).all()
    return out, params


def panels(y, g, ids, p):
    n = len(y)
    for key, score in zip(cv.up.PANELS, p, strict=True):
        yield key, cv.up.late_transfer.inputs(key, ids, g, n)[0], score
    path = cv.OUT / "replay.npz"
    assert cv.b.sha256(path) == json.loads((cv.REPORT / "sixfold.json").read_text())["sha256"]
    with np.load(path) as z:
        cv.equal(z["ids"], ids[:n])
        cv.equal(z["fold"], cv.folds(g, n))
        yield "sixfold", z["fold"], z["upward_prices"]


def run():
    x, y, g, ids, base = cv.at.inputs()
    pay, other, arrays = design(x, g, ids)
    i = pay[pay < len(y)]
    j = other[other < len(y)]
    assert len(i) == 3200 and len(j) == 1777
    print("eligible", len(i), len(j), flush=True)
    parts = []
    totals = {}
    coef = []
    for key, f, p in panels(y, g, ids, base):
        alt, params = panel(y, g, f, i, j, arrays)
        coef.extend(params)
        parts.append((p[i], alt))
        combined = 0.75 * p[i] + 0.25 * alt

        def count(a):
            return ((a >= 0.5) == y[i]).sum(axis=-1).tolist()

        totals[key] = dict(
            base=count(p[i]),
            native=count(alt),
            mixed=count(combined),
            all_passengers=(count(combined[0]) + int(((p >= 0.5) == y).sum()) - count(p[i])),
        )
        print(key, totals[key], flush=True)

    def compare(items):
        native = [(b[1], b[:1]) for _, b in items]
        mixed = [(a, 0.75 * a + 0.25 * b) for a, b in items]
        diff, _ = cv.up.sleep_propensity.assess(y[i], g[i], native, ["vs_separate"])
        metrics, ok = cv.up.sleep_propensity.assess(y[i], g[i], mixed, ARMS)
        return dict(native=diff["vs_separate"], mix=metrics), ok

    earlier, passed = compare(parts[:-1])
    last, _ = compare(parts[-1:])
    advance = passed and all(
        result[m][0] > 0 for result in [earlier["native"], last["mix"]["shared"]] for m in ["net", "log_gain"]
    )
    stats = dict(
        protocol="eac8f6fa",
        names=ARMS,
        n=len(i),
        test=len(pay) - len(i),
        donor_rows=len(j),
        totals=totals,
        order=["mean", "lower", "upper"],
        coefficients=[*FEES, "gap", "height", "slope", "curvature", "deck"],
        mean=np.mean(coef, axis=0).round(5).tolist(),
        previous=earlier,
        sixfold=last,
        advance=bool(advance),
        limits="Development only. The two payment states are inferred from the unlabeled manifest. The nonpayer contribution to the paid likelihood is confined to shared spatial coefficients.",
    )
    print("advance", advance, flush=True)
    (cv.REPORT / "linear_location.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
