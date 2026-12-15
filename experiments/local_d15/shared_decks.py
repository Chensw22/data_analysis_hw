"""Shared Earth price-track refreshes with fixed route effects and marginal rates."""

import json
import numpy as np
from scipy.special import expit
from experiments.local_d15 import conditional_decks as cd, route_within as rw
from experiments.local_d15.route_within import rd, rr, td

PROTOCOL = "c66132a1"
NAMES = ("shared", "joint", "joint_shared")
SCREEN = ("shared", "independent", "joint", "joint_shared")


def shared(pi, emit, gap):
    # The simultaneous redraw matrix has eigenvalue one on the stationary
    # component and zero on all others. Keep the original reversible basis.
    eig, left, right = cd.spectrum(pi)
    eig[:-1] = 0.5 * (eig[:-1] - 1)
    generator = 0.5 * (cd.generator(pi) + pi[None, :] - np.eye(9))
    np.testing.assert_allclose((left * eig) @ right, generator, atol=1e-12, rtol=0)
    np.testing.assert_allclose(generator.sum(1), 0, atol=1e-12)
    np.testing.assert_allclose(pi @ generator, 0, atol=1e-12)
    decay = np.exp(gap[:, None] * eig)
    ll, a = cd.scan(pi, emit, decay, left, right)
    rev, b = cd.scan(pi, emit[::-1].copy(), np.vstack([np.ones(9), decay[:0:-1]]), left, right)
    np.testing.assert_allclose(rev, ll, atol=1e-8, rtol=0)
    mass = a * b[::-1] / pi
    return mass / mass.sum(1, keepdims=True)


def tracks(L, t, q, prior, cfg, w, obs):
    emit = np.ones((len(L), 9))
    emit[t] = cd.emission(w[t], obs)
    order, gap = cd.ordered(L, cfg["width"])
    j, steps = cd.ordered(L[t], cfg["width"])
    base = np.outer(prior, prior).ravel()
    joint = cd.fit(base, cd.BASES[0], emit[t[j]], steps)
    ix = np.argsort(order)[q]
    ordered = emit[order]
    # The two joint arms use exactly the same fit at independent refresh times.
    state = np.stack(
        [
            shared(base, ordered, gap),
            cd.evaluate(base, ordered, gap, True),
            cd.evaluate(joint, ordered, gap, True),
            shared(joint, ordered, gap),
        ]
    )[:, ix].reshape(len(SCREEN), len(q), 3, 3)
    return state.sum(3), state.sum(2), joint


def screen(source, deck, fold):
    L, u, r, groups, _ = source
    pred = np.full((len(SCREEN), len(deck), 3), np.nan)
    for k in range(5):
        t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        assert not np.intersect1d(groups[t], groups[q]).size
        prior, cfg, w, obs = rr.fit(t, L, deck[t], u, r)
        low, high, _ = tracks(L, t, q, prior, cfg, w, obs)
        mixture = (1 - w[q, None]) * low + w[q, None] * high
        pred[:, q] = cfg["error"] * prior + (1 - cfg["error"]) * mixture
        ref = rr.predict(L[t], L[q], np.r_[w[t], w[q]], obs, prior, cfg)
        np.testing.assert_allclose(pred[1, q], ref, atol=1e-10, rtol=0)
    assert (pred > 0).all()
    np.testing.assert_allclose(pred.sum(2), 1, atol=1e-10, rtol=0)
    return td.metrics(deck, pred)


def variants(x, g, pay, original, route):
    assert "Transported" not in x and "Name" not in x
    h, idx, groups, f, L, s, u, r, deck = next(rr.visible())
    assert h == 0
    q = np.searchsorted(pay, idx)
    np.testing.assert_array_equal(pay[q], idx)
    np.testing.assert_array_equal(g[idx], groups)
    source = L, u, r, groups, rd.banks(groups, L, s, x.Destination.iloc[idx].to_numpy())
    checks = dict(protocol=PROTOCOL, screen_order=SCREEN, alternatives=NAMES)
    for name, fold in (("random", f), ("block", (groups // 128) % 5)):
        checks[name] = screen(source, deck, fold)

    ref = json.loads((rw.cv.REPORT / "route_decks.json").read_text())["deck"]["Earth"]["random"]
    params, _ = rw.fold_fit(source, deck, f, ref)
    logd, weights, logt = rw.full(source, deck)
    cfg = json.loads((rr.dp.REPORT / "deck_calibration.json").read_text())["settings"][0]
    prior = np.bincount(deck) / len(deck)
    obs = (1 - cfg["error"]) * np.eye(3)[deck] + cfg["error"] * prior[deck, None]
    rows = np.arange(len(deck))
    w = weights[:, 1]
    low, high, joint = tracks(L, rows, rows, prior, cfg, w, obs)
    dist = cfg["error"] * prior + (1 - cfg["error"]) * np.stack([low, high], axis=2)
    np.testing.assert_allclose(dist[1], np.exp(logd), atol=1e-10, rtol=0)

    def posterior(beta, d):
        return rw.likelihood(beta, (np.log(d), weights, logt))[1][rows, deck].clip(1e-6, 1 - 1e-6)

    A, B, R, S, Z, V = original
    plain = posterior(params[1], dist[1])
    np.testing.assert_allclose(plain, expit(V[q]), atol=1e-10, rtol=0)
    post = np.stack([posterior(params[0], d) for d in dist])

    def option(p):
        v = V.copy()
        v[q] = np.log(p / (1 - p))
        return A, B, R, S, np.c_[Z[:, :-1], 0.3 * v - Z[:, -2]], v

    for a, b in zip(option(post[1]), route, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-8, rtol=0)
    checks.update(
        stationary=True,
        joint_prior=joint.tolist(),
        route_params=params[0].tolist(),
        original_error=float(abs(plain - expit(V[q])).max()),
        route_error=float(abs(post[1] - expit(route[-1][q])).max()),
        mean_abs_change=abs(post - post[1]).mean(1).tolist(),
    )
    return [option(post[SCREEN.index(name)]) for name in NAMES], checks


def run():
    from threadpoolctl import threadpool_limits
    from experiments.local_d15 import proper_scores as scores

    with threadpool_limits(1):
        args, design, original, route, panels, folds, current, previous, fresh_bill, digests = scores.inputs()
        x, y, g, _ = args
        pay, _, _, _, _, _, paid = design
        opts, checks = variants(x, g, pay, original, route)
        parts = []
        for i, (name, f, ref) in enumerate(zip(panels, folds, current, strict=True)):
            bills = np.stack(
                [rw.dt.ft.update_bill(x, y, g, f, pay, a)[paid] for a in (original, route, *opts)]
            )
            np.testing.assert_allclose(
                previous[i, paid] + 0.25 * (bills[1] - bills[0]), ref[paid], atol=1e-12, rtol=0
            )
            if name == "fresh":
                np.testing.assert_array_equal(bills[1], fresh_bill[paid])
            out = np.tile(ref, (len(opts), 1))
            out[:, paid] += 0.25 * (bills[2:] - bills[1])
            assert ((out > 0) & (out < 1)).all()
            parts.append((ref, out))
            print(name, scores.po.paired(y, slice(None), ref, out[0]), flush=True)
        result = scores.evaluate(args, folds, panels, parts, NAMES)
        result.update(
            protocol=PROTOCOL,
            sources=digests,
            panels=panels,
            methods=NAMES,
            checks=checks,
            joint_increment={
                name: scores.po.paired(y, slice(None), out[1], out[2])
                for name, (_, out) in zip(panels, parts, strict=True)
            },
            limits="Earth deck predictions inspected before transport comparison. Shared development labels.",
        )
        (rw.cv.REPORT / "shared_decks.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
