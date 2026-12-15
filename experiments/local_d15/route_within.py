"""Fit destination effects separately within latent price states by nested deck masking."""

import json
from itertools import combinations
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits
from experiments.local_d15 import route_decks as rd
from experiments.local_d15.route_decks import cv, lin, ct, sc, rr, dt, td

PROTOCOL = "e0b7d422"
NAMES = ("separate", "shared", "unit", "low_only", "high_only")
DECK = ("separate", "base", *NAMES[1:])


def table(prior, cfg, lo, hi, w, T):
    dist = cfg["error"] * prior + (1 - cfg["error"]) * np.stack([lo, hi], axis=1)
    np.testing.assert_allclose(dist.sum(-1), 1, rtol=0, atol=1e-10)
    return np.log(dist), np.stack([1 - w, w], axis=1), np.log(T)


def likelihood(params, data, labels=None):
    logd, p, u = data
    prob = softmax(logd + params[None, :, None] * u[:, None, :], axis=2)
    joint = p[:, :, None] * prob
    mixture = joint.sum(1)
    if labels is None:
        return mixture, joint[:, 1] / mixture
    i = np.arange(len(labels))
    likelihood = mixture[i, labels]
    mass = joint[i, :, labels] / likelihood[:, None]
    grad = mass * (u[i, labels, None] - (u[:, None, :] * prob).sum(2))
    return 0.5 * params @ params - np.log(likelihood).sum(), params - grad.sum(0)


def fit(data, labels):
    init = np.array([0.4, 0.7])
    eps = 1e-5

    def fun(b):
        return likelihood(b, data, labels)

    numeric = np.array([(fun(init + e)[0] - fun(init - e)[0]) / (2 * eps) for e in eps * np.eye(2)])
    gap = float(abs(numeric - fun(init)[1]).max())
    assert gap < 1e-6

    def shared(v):
        val, d = fun(np.repeat(v, 2))
        return val - 0.5 * v @ v, np.array([d.sum() - v[0]])

    out = []
    for obj, d in ((fun, 2), (shared, 1)):
        solutions = [
            minimize(obj, np.full(d, z), method="L-BFGS-B", jac=True, options=dict(gtol=1e-8, ftol=1e-13))
            for z in (0.0, 1.0)
        ]
        best = min(solutions, key=lambda item: item.fun)
        assert abs(best.jac).max() < 1e-4
        out.append(np.broadcast_to(best.x, (2,)))
    return np.array([out[0], [0.0, 0.0], out[1], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]), gap


def masked(source, t, q, deck):
    L, u, r, g, bank = source
    assert not np.intersect1d(g[t], g[q]).size
    prior, cfg, w, obs = rr.fit(t, L, deck, u, r)
    T = rd.contrast(bank, t, q, deck, prior)
    lo, hi = rr.tracks(L[t], L[q], np.r_[w[t], w[q]], obs, prior, cfg)
    return table(prior, cfg, lo, hi, w[q], T)


def fold_fit(source, deck, f, ref):
    pack = {}
    rows = np.arange(len(f))
    for size in (1, 2):
        for pair in combinations(range(5), size):
            q = np.flatnonzero(np.isin(f, pair))
            t = np.flatnonzero(~np.isin(f, pair))
            pack[pair] = (q, masked(source, t, q, deck[t]))

    def collect(outer):
        sequence = []
        for j in range(5):
            if j == outer:
                continue
            key = (j,) if outer is None else tuple(sorted((outer, j)))
            q, data = pack[key]
            select = f[q] == j
            sequence.append((q[select], *[a[select] for a in data]))
        active, *design = [np.concatenate(cols) for cols in zip(*sequence, strict=True)]
        cv.equal(np.sort(active), rows if outer is None else rows[f != outer])
        return fit(design, deck[active])

    pred = np.full((len(DECK), len(f), 3), np.nan)
    estimates = []
    errs = []
    for k in range(5):
        beta, gap = collect(k)
        q, data = pack[k,]
        pred[:, q] = np.stack([likelihood(b, data)[0] for b in beta])
        estimates.append(beta[:3].round(6).tolist())
        errs.append(gap)
    assert (pred > 0).all()
    metrics = td.metrics(deck, pred)
    for k, val in metrics.items():
        if k != "n":
            cv.equal(np.asarray(val)[[1, 3]], np.array(ref[k])[[1, 3]])
    params, gap = collect(None)
    print(
        "exponents",
        params[[0, 2]],
        metrics["correct"],
        metrics["log_gain"],
        metrics["brier_reduction"],
        flush=True,
    )
    record = dict(
        metrics=metrics, folds=estimates, max_gradient_error=max(*errs, gap), final=params.round(7).tolist()
    )
    return params, record


def full(source, deck, *, home=0):
    L, u, r, g, bank = source
    q = np.arange(len(g))
    prior = np.bincount(deck) / len(g)
    cfg = json.loads((rr.dp.REPORT / "deck_calibration.json").read_text())["settings"][home]
    w = expit(u + cfg["bias"] + cfg["scale"] * r)
    T = rd.contrast(bank, q, q, deck, prior)
    j = np.argsort(L, kind="stable")
    inv = np.argsort(j)
    obs = (1 - cfg["error"]) * np.eye(3)[deck[j]] + cfg["error"] * prior[deck[j], None]
    emit = (1 - w[j, None, None]) * obs[:, :, None] + w[j, None, None] * obs[:, None, :]
    keep = np.r_[0.0, np.exp(-np.diff(L[j]) / cfg["width"])]
    prior_state = rr.dp.scan(emit, keep, prior)
    tail = rr.dp.scan(emit[::-1], np.r_[0.0, keep[:0:-1]], prior)[::-1]
    joint = (prior_state * tail / np.outer(prior, prior))[inv]
    joint /= joint.sum((1, 2), keepdims=True)
    return table(prior, cfg, joint.sum(2), joint.sum(1), w, T)


def variants(x, g, pay, arrays):
    A, B, R, S, Z, V = arrays
    h, idx, groups, f, L, s, u, r, deck = next(iter(rr.visible()))
    cv.equal(h, 0)
    q = np.searchsorted(pay, idx)
    cv.equal(pay[q], idx)
    cv.equal(g[idx], groups)
    route = x.Destination.iloc[idx].to_numpy()
    source = L, u, r, groups, rd.banks(groups, L, s, route)
    ref = json.loads((cv.REPORT / "route_decks.json").read_text())["deck"]["Earth"]
    beta, random = fold_fit(source, deck, f, ref["random"])
    _, block = fold_fit(source, deck, (groups // 128) % 5, ref["block"])
    visible = full(source, deck)
    logd, w, logt = visible
    np.testing.assert_allclose(w[:, 1].clip(1e-6, 1 - 1e-6), expit(Z[q, -2] / 0.3), rtol=0, atol=1e-10)
    observed = np.stack([likelihood(b, visible)[1][np.arange(len(deck)), deck] for b in beta])
    np.testing.assert_allclose(observed[1].clip(1e-6, 1 - 1e-6), expit(V[q]), rtol=0, atol=1e-10)
    diff = np.log((np.exp(logd) * np.exp(logt)[:, None, :]).sum(2))
    # At unit strength, conditioning on deck divides each track by its own normalizer.
    np.testing.assert_allclose(
        observed[3],
        expit(np.log(observed[1] / (1 - observed[1])) + diff[:, 0] - diff[:, 1]),
        rtol=0,
        atol=1e-10,
    )

    def option(p):
        v = V.copy()
        v[q] = np.log(p.clip(1e-6, 1 - 1e-6) / (1 - p.clip(1e-6, 1 - 1e-6)))
        return A, B, R, S, np.c_[Z[:, :-1], 0.3 * v - Z[:, -2]], v

    opts = [arrays, *[option(obs) for j, obs in enumerate(observed) if j != 1]]
    for o in opts:
        cv.equal(o[4][:, -2], Z[:, -2])
    return opts, dict(
        random=random,
        block=block,
        mean_abs_change=abs(observed - observed[1]).mean(1).tolist(),
        large=(abs(observed - observed[1]) > 0.1).sum(1).tolist(),
    )


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    pay, _, arrays = lin.design(x, g, ids)
    options, details = variants(x, g, pay, arrays)
    f, final, _, hashes = sc.inputs(y, g, ids)
    out = [dt.assess(args, pay, options, f % m, ref) for m, ref in zip((6, 12), final[1:], strict=True)]
    cv.equal(out[0][2], out[1][2])
    i = out[0][2]
    stats, ok = ct.summarize(y, g, final, [s[0] for s in out], np.isin(np.arange(len(y)), i), NAMES)
    native, _ = cv.up.sleep_propensity.assess(y[i], g[i], [s[1] for s in out], NAMES)
    for rec in native.values():
        rec["net_by_split"] = np.subtract(rec["fixed"], rec["harmed"]).tolist()
    deck_ok = (
        min(details[t]["metrics"][m][0] for t in ("random", "block") for m in ("log_gain", "brier_reduction"))
        > 0
    )
    keep = (
        deck_ok
        and ok
        and min(native["separate"]["net_by_split"] + native["separate"]["by_split_log_gain"]) > 0
    )
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        order=DECK,
        details=details,
        deck_passed=deck_ok,
        native=native,
        stats=stats,
        advance=bool(keep),
        limits="The conditional interpretation was informed by earlier comparisons. Deck weights are fit without transport outcomes and evaluation partitions share passengers.",
    )
    (cv.REPORT / "route_within.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
