"""Infer two latent deck assignments along each planet's raw-bill ordering."""

import json
from numba import njit
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import joint_sequence as j
from experiments.local_d14.joint_sequence import REPORT, ps, sq, up

NAMES = ("coupled", "unlabelled", "narrow", "wide", "aligned", "random", "initial")


def layouts(x, g, rows):
    for h, i, L, _, a, r, _ in ps.ap.inputs(x, g):
        if h > 1:
            continue
        use = np.isin(i, rows) & x.Deck.iloc[i].notna().to_numpy()
        k = np.searchsorted(rows, i[use])
        up.equal(rows[k], i[use])
        decks, code, freq = np.unique(
            x.Deck.iloc[rows[k]].to_numpy(), return_inverse=True, return_counts=True
        )
        assert "".join(decks) == ("EFG", "DEF")[h]
        prior = freq / len(k)
        measured = 0.97 * np.eye(3)[code] + 0.03 * prior[code, None]
        z = L - ps.ap.AGE[h, a] - ps.ap.ROUTE[h, r]
        idx = np.zeros(len(k))
        seq = [sq.sequence(idx, v[use], shuffle) for v, shuffle in [(L, False), (z, False), (L, True)]]
        yield k, prior, measured, seq


@njit
def scan(emit, keep, prior):
    msg = np.empty_like(emit)
    joint = np.outer(prior, prior)
    lo = prior.copy()
    hi = prior.copy()
    # A vector ties the two persistence rates. A two-column array keeps them distinct.
    for i in range(len(keep)):
        if keep.ndim == 1:
            s = t = keep[i]
        else:
            s, t = keep[i, 0], keep[i, 1]
        total = 0.0
        for a in range(3):
            for b in range(3):
                if keep.ndim == 1:
                    p = (
                        s * s * joint[a, b]
                        + (1 - s) * (1 - s) * prior[a] * prior[b]
                        + s * (1 - s) * (lo[a] * prior[b] + prior[a] * hi[b])
                    )
                else:
                    p = (
                        s * t * joint[a, b]
                        + (1 - s) * (1 - t) * prior[a] * prior[b]
                        + s * (1 - t) * lo[a] * prior[b]
                        + t * (1 - s) * prior[a] * hi[b]
                    )
                msg[i, a, b] = p
                joint[a, b] = p * emit[i, a, b]
                total += joint[a, b]
        for a in range(3):
            lo[a] = hi[a] = 0.0
        for a in range(3):
            for b in range(3):
                joint[a, b] /= total
                lo[a] += joint[a, b]
                hi[b] += joint[a, b]
    return msg


def infer(prior, measured, seq, w, low, high, width):
    order, gap = seq
    lo = (1 - w[:, None, None]) * measured[:, :, None]
    up = w[:, None, None] * measured[:, None, :]
    emission = lo * low[:, None, None] + up * high[:, None, None]
    s = np.exp(-gap / width)
    obs = emission[order]
    left = scan(obs, s, prior)
    right = scan(obs[::-1], np.r_[0.0, s[:0:-1]], prior)[::-1]
    both = left * right / np.outer(prior, prior)
    # Integrate the visible deck of the query exactly once, excluding the query's own outcome.
    result = np.empty(len(order))
    result[order] = (both * up[order]).sum((1, 2)) / (both * (lo + up)[order]).sum((1, 2))
    return result


def estimates(data, arrays, t, q, labels):
    a, b, w = sq.response(arrays, t, labels, "conditional")
    low, high = np.ones((2, len(a)))
    low[t] = np.where(labels, a[t], 1 - a[t])
    high[t] = np.where(labels, b[t], 1 - b[t])
    assert (low[q] == 1).all() and (high[q] == 1).all()
    votes = np.tile(w, (len(NAMES), 1))
    for k, prior, d, seq in data:
        observed = (low[k], high[k])
        for col, index in [(0, 0), (1, 0), (4, 1), (5, 2)]:
            context = (np.ones(len(k)),) * 2 if col == 1 else observed
            pair = np.array([infer(prior, d, seq[index], w[k], *context, scale) for scale in (5.0, 50.0)])
            votes[col, k] = pair.mean(0)
            if col == 0:
                votes[2:4, k] = pair
    return a[q] + (b[q] - a[q]) * votes[:, q]


def run():
    x, y, g, ids, base = sq.age_transfer.inputs()
    n = len(y)
    rows, _, arrays, seq = j.design(x, g)
    X, Z, U, Q = arrays
    assert Z.shape[1] == 67
    plain = X, Z[:, :31], U, Q
    data = list(layouts(x, g, rows))
    i = rows[rows < n]
    pos = np.sort(np.concatenate([k[k < len(i)] for k, *_ in data]))
    take = i[pos]
    ref = json.loads((REPORT / "joint_sequence.json").read_text())
    native, paired, parts, counts = [], [], [], []
    for index, (key, p) in enumerate(zip(up.PANELS, base, strict=True)):
        f = ps.late_transfer.inputs(key, ids, g, n)[0][i]
        out = np.full((len(NAMES), len(i)), np.nan)
        baseline = np.empty(len(i))
        for fold in np.unique(f):
            t, q = np.where(f != fold)[0], np.where(f == fold)[0]
            assert not np.intersect1d(g[i[t]], g[i[q]]).size
            labels = y[i[t]]
            init = ps.coefficients(arrays, t, labels, "conditional")[0]
            beta = j.fit(init, j.fitdata(arrays, seq, t, labels))
            baseline[q] = j.forecast(beta, arrays, seq, t, q, labels)
            out[:, q] = estimates(data, plain, t, q, labels)
        assert int(((baseline >= 0.5) == y[i]).sum()) == ref["correct"][index][1]
        assert np.isfinite(out).all()
        native.append((out[-1, pos], out[:-1, pos]))
        paired.append((baseline[pos], out[:, pos]))
        final = np.tile(p, (len(NAMES), 1))
        final[:, take] = 0.75 * p[take] + 0.25 * out[:, pos]
        parts.append((p, final))
        correct = ((np.vstack([baseline, out])[:, pos] >= 0.5) == y[take]).sum(1).tolist()
        counts.append(correct)
        print(key, correct, flush=True)
    assess = ps.sleep_propensity.assess
    basic, _ = assess(y[take], g[take], native, NAMES[:-1])
    vs_joint, _ = assess(y[take], g[take], paired, NAMES)
    full, ok = assess(y, g, parts, NAMES)
    ok = ok and all(v["coupled"][metric][0] > 0 for v in (basic, vs_joint) for metric in ("net", "log_gain"))
    result = dict(
        protocol="06f49573",
        panels=up.PANELS,
        arms=["joint", *NAMES],
        n=len(take),
        correct=counts,
        order=["mean", "lower", "upper"],
        vs_initial=basic,
        vs_joint=vs_joint,
        full=full,
        advance=bool(ok),
        limits="Exploratory model informed by label-conditioned pair counts. Only training bookings contribute outcome likelihoods. All six splits reuse the same labels.",
    )
    (REPORT / "deck_process.json").write_text(json.dumps(result, indent=2) + "\n")


FITTED = ("joint", "conditional", "fixed", "posthoc")


def config(bank, width, eps):
    k, prior, measured, seqs = bank
    order, gap = seqs[0]
    deck = measured.argmax(1)[order]
    obs = (1 - eps) * np.eye(3)[deck] + eps * prior[deck, None]
    return k[order], prior, obs, np.exp(-gap / width)


@njit
def track(prior, obs, keep, u, v):
    n = len(u)
    emit = np.empty((n, 3, 3))
    for idx in range(n):
        for a in range(3):
            for b in range(3):
                emit[idx, a, b] = u[idx] * obs[idx, a] + v[idx] * obs[idx, b]
    left = scan(emit, keep, prior)
    rev = np.zeros_like(keep)
    rev[1:] = keep[:0:-1]
    right = scan(emit[::-1], rev, prior)[::-1]
    loglik = 0.0
    post = np.zeros_like(u)
    for idx in range(n):
        mass = den = num = 0.0
        for a in range(3):
            for b in range(3):
                p = left[idx, a, b]
                mass += p * emit[idx, a, b]
                factor = p * right[idx, a, b] / (prior[a] * prior[b])
                den += factor * emit[idx, a, b]
                num += factor * v[idx] * obs[idx, b]
        post[idx] = num / den
        loglik += np.log(mass)
    return loglik, post


def calibrate(data, arrays):
    from scipy.optimize import minimize
    from scipy.special import expit

    _, _, U, Q = arrays
    specs = []
    for bank in data:

        def loss(x):
            k, prior, obs, keep = config(bank, np.exp(x[3]), expit(x[2]))
            w = expit(x[0] + U[k] + x[1] * Q[k])
            return -track(prior, obs, keep, 1 - w, w)[0]

        model = minimize(
            loss,
            [0.0, 1.0, -3.0, np.log(25)],
            method="L-BFGS-B",
            bounds=[(-4, 4), (-3, 3), (-12, -0.1), (-3, 7.0)],
        )
        assert model.success
        a, b, c, d = model.x
        specs.append(
            dict(
                bias=float(a),
                scale=float(b),
                error=float(expit(c)),
                width=float(np.exp(d)),
                ll=-float(model.fun),
            )
        )
    return specs


def context(banks, total, specs):
    active = [config(bank, s["width"], s["error"]) for bank, s in zip(banks, specs, strict=True)]
    rest = np.setdiff1d(np.arange(total), np.concatenate([c[0] for c in active]))
    return rest, active


def partition(ctx, u, v):
    rest, active = ctx
    z = u[rest] + v[rest]
    ll = np.log(z).sum()
    post = np.empty(len(u))
    post[rest] = v[rest] / z
    for i, p, obs, s in active:
        score, post[i] = track(p, obs, s, u[i], v[i])
        ll += score
    return ll, post


def objective(beta, arrays, ctx, t, labels, conditional, predict=None):
    from scipy.special import expit

    X, Z, U, Q = arrays
    d = X.shape[1]
    score = X @ beta[:d]
    w = expit(U + Q + Z @ beta[d:-1])
    gap = 3 * beta[-1]
    sign = 2.0 * labels - 1
    u = 1 - w
    v = w.copy()
    u[t] *= expit(sign * score[t])
    v[t] *= expit(sign * (score[t] + gap))
    ll, h = partition(ctx, u, v)
    if predict is not None:
        q = predict
        assert not np.intersect1d(q, t).size
        return (1 - h[q]) * expit(score[q]) + h[q] * expit(score[q] + gap)
    center = w
    if conditional:
        marginal, center = partition(ctx, 1 - w, w)
        ll -= marginal
    above = h[t] * (expit(score[t] + gap) - labels)
    ds = above + (1 - h[t]) * (expit(score[t]) - labels)
    grad = np.r_[X[t].T @ ds, Z.T @ (center - h), 3 * above.sum()]
    return 0.5 * beta @ beta - ll, grad + beta


def train_track(augmented, layout, t, q, labels, b0, cond=False):
    args = (augmented, layout, t, labels, cond)
    result = ps.minimize(
        objective,
        b0,
        args=args,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] * (len(b0) - 1) + [(0, None)],
        options=dict(ftol=1.0e-10, maxiter=1300, maxcor=25),
    )
    assert result.success, result.message
    return objective(result.x, *args, predict=q)


def compare_fits(data, ctx, fixed, arrays, plain, seq, t, q, labels):
    X, Z, U, Q = plain
    augmented = X, np.c_[Z, 0.5 * Z[:, :3] * Q[:, None]], U, Q
    b0 = ps.coefficients(augmented, t, labels, "conditional")[0]
    main = []
    for layout, cond in [(ctx, False), (ctx, True), (fixed, False)]:
        main.append(train_track(augmented, layout, t, q, labels, b0, cond))
    main.append(objective(b0, augmented, ctx, t, labels, False, q))
    previous = estimates(data, plain, t, q, labels)[0]
    initial = ps.coefficients(arrays, t, labels, "conditional")[0]
    beta = j.fit(initial, j.fitdata(arrays, seq, t, labels))
    base = j.forecast(beta, arrays, seq, t, q, labels)
    return np.stack([previous, base, *main])


def fitted():
    x, y, g, ids, base = sq.age_transfer.inputs()
    rows, _, arrays, seq = j.design(x, g)
    X, Z, U, Q = arrays
    plain = X, Z[:, :31], U, Q
    data = list(layouts(x, g, rows))
    settings = calibrate(data, arrays)
    print(settings, flush=True)
    ctx = context(data, len(rows), settings)
    fixed = context(data, len(rows), [dict(width=50.0, error=0.03)] * 2)
    i = rows[rows < len(y)]
    pos = np.setdiff1d(np.arange(len(i)), ctx[0])
    take = i[pos]
    old = json.loads((REPORT / "deck_process.json").read_text())
    parts, prev, joint, counts = [], [], [], []
    for index, (key, p) in enumerate(zip(up.PANELS, base, strict=True)):
        f = ps.late_transfer.inputs(key, ids, g, len(y))[0][i]
        out = np.full((2 + len(FITTED), len(i)), np.nan)
        for fold in np.unique(f):
            t, q = np.where(f != fold)[0], np.where(f == fold)[0]
            assert not np.intersect1d(g[i[t]], g[i[q]]).size
            out[:, q] = compare_fits(data, ctx, fixed, arrays, plain, seq, t, q, y[i[t]])
        assert np.isfinite(out).all()
        scores = out[:, pos]
        correct = ((scores >= 0.5) == y[take]).sum(1)
        up.equal(correct[[1, 0]], old["correct"][index][:2])
        prev.append((scores[0], scores[2:]))
        joint.append((scores[1], scores[2:]))
        blend = np.tile(p, (len(FITTED), 1))
        blend[:, take] = 0.75 * p[take] + 0.25 * scores[2:]
        parts.append((p, blend))
        counts.append(correct.tolist())
        print(key, correct, flush=True)
    assess = ps.sleep_propensity.assess
    simple, _ = assess(y[take], g[take], prev, FITTED)
    other, _ = assess(y[take], g[take], joint, FITTED)
    full, ok = assess(y, g, parts, FITTED)
    ok = ok and all(m["joint"][k][0] > 0 for m in (simple, other) for k in ("net", "log_gain"))
    out = dict(
        protocol="e74aa2d2",
        panels=up.PANELS,
        arms=["coupled", "price_sequence", *FITTED],
        n=len(take),
        correct=counts,
        settings=settings,
        order=["mean", "lower", "upper"],
        vs_coupled=simple,
        vs_price_sequence=other,
        full=full,
        advance=bool(ok),
        limits="Widths estimated on visible decks. Labels reused for design. Fixed control uses the earlier width 50.",
    )
    (REPORT / "deck_fit.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    with threadpool_limits(1):
        if "--fit" in sys.argv:
            fitted()
        else:
            run()
