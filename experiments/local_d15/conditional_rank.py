"""Integrate each passenger's true bill conditional on the proposed latent price state."""

import json
import numpy as np
from scipy.special import expit
from numpy.polynomial.hermite import hermgauss
from threadpoolctl import threadpool_limits
from experiments.local_d15 import posterior_rank as pr

ps, rr, rw, cv = pr.ps, pr.rr, pr.rw, pr.cv
PROTOCOL = "d316222e"
METHODS = ("conditional", "center", "pooled", "swapped", "check9")
RULES = [hermgauss(n) for n in (17, 9)]


def mixtures(h, groups, L, sd, off):
    rng = np.random.default_rng(pr.gp.pt.SEED + h)
    z = L - off
    ratio = sd**2 / (sd**2 + 0.15**2)
    center = np.zeros(len(z))
    items = [[] for _ in z]
    for q, mass, support, pair in pr.grid(h, groups, z, sd, rng):
        for prob, loc, broad, m in pair:
            for r, i in enumerate(np.flatnonzero(q)):
                sl = slice(m.indptr[r], m.indptr[r + 1])
                j = m.indices[sl]
                weight = np.r_[m.data[sl] * mass[j], broad[r]]
                mu = np.r_[ratio[i] * (support[j] - loc[r]), 0.0]
                noise = np.full(len(mu), 0.15 * np.sqrt(ratio[i]))
                noise[-1] = sd[i]
                evidence = prob * weight.sum()
                weight /= weight.sum()
                items[i].append((mu, noise, weight, evidence))
    gap = []
    for i, row in enumerate(items):
        low, high = row
        mix = high[-1] / (low[-1] + high[-1])
        means = [a @ p for a, _, p, _ in row]
        center[i] = L[i] + (1 - mix) * means[0] + mix * means[1]
        gap.append(abs(means[0] - means[1]))
    assert np.isfinite(center).all()
    exact = L + pr.shifts(h, groups, z, sd)[0][0]
    # Match the reference's floating point reduction for the optimizer's numerical derivatives.
    np.testing.assert_allclose(center, exact, atol=1e-9, rtol=0)
    return exact, items, np.array(gap)


def probes(L, center, row):
    # Evaluate the two conditional laws on distinct nodes. The first node is the old point estimate.
    pos = [np.array([center])]
    wt = []
    mix = row[1][-1] / (row[0][-1] + row[1][-1])
    for nodes, weights in RULES:
        for mu, sd, p, _ in row:
            grid = L + mu[:, None] + sd[:, None] * np.sqrt(2.0) * nodes
            v = p[:, None] * weights / weights.sum()
            keep = v > 1e-14
            pos.append(grid[keep])
            wt.append(v[keep] / v[keep].sum())
    return np.concatenate(pos), wt, mix


def means(grid, probes):
    low, high = grid
    out = np.empty((len(METHODS), 2, len(probes), 3))
    off = 0
    for j, (positions, wt, mix) in enumerate(probes):
        out[1, 0, j] = low[off]
        out[1, 1, j] = high[off]
        off += 1
        values = []
        for mass in wt:
            end = off + len(mass)
            values.append(np.stack([mass @ low[off:end], mass @ high[off:end]]))
            off = end
        a, b, c, d = values
        out[0, :, j] = a[0], b[1]
        out[2, :, j] = (1 - mix) * a + mix * b
        out[3, :, j] = b[0], a[1]
        out[4, :, j] = c[0], d[1]
    assert off == len(low) == len(high)
    return out


def predict(probes, position, t, q, prior, cfg, w, obs):
    points = [probes[i] for i in q]
    grid = rr.tracks(position[t], np.concatenate([p[0] for p in points]), w[t], obs, prior, cfg)
    return means(grid, points)


def held(inputs, g, f, deck):
    probes, position, u, r = inputs
    out = np.full((len(METHODS), len(deck), 3), np.nan)
    for k in range(5):
        t, held = np.flatnonzero(f != k), np.flatnonzero(f == k)
        assert not np.intersect1d(g[t], g[held]).size
        prior, cfg, w, obs = rr.fit(t, position, deck[t], u, r)
        for start in range(0, len(held), 32):
            q = held[start : start + 32]
            table = predict(probes, position, t, q, prior, cfg, w, obs)
            prob = table[:, 0] * (1 - w[q, None]) + table[:, 1] * w[q, None]
            out[:, q] = prior * cfg["error"] + (1 - cfg["error"]) * prob
    np.testing.assert_allclose(out.sum(-1), 1, rtol=0, atol=1e-9)
    return out


def full(h, inputs, deck, source, beta):
    probes, position, u, r = inputs
    cfg = json.loads((rr.dp.REPORT / "deck_calibration.json").read_text())["settings"][h]
    prior = np.bincount(deck) / len(deck)
    obs = (1 - cfg["error"]) * np.eye(3)[deck] + cfg["error"] * prior[deck, None]
    w = expit(u + cfg["bias"] + cfg["scale"] * r)
    order = np.argsort(position, kind="stable")
    seq = np.empty((len(METHODS), 2, len(deck), 3))
    for i in range(len(deck)):
        t = order[order != i]
        seq[:, :, i : i + 1] = predict(probes, position, t, [i], prior, cfg, w, obs[t])
    np.testing.assert_allclose(seq.sum(-1), 1, rtol=0, atol=1e-9)
    q = np.arange(len(deck))
    T = rw.rd.contrast(source[-1], q, q, deck, prior)

    def observed(tab, scale=beta):
        return rw.likelihood(scale, tab)[1][q, deck].clip(1e-6, 1 - 1e-6)

    tab = rw.full(source, deck, home=h)
    original, route = observed(tab, np.zeros(2)), observed(tab)
    center = observed(rw.full((position, *source[1:]), deck, home=h))
    recalculated = np.stack([observed(rw.table(prior, cfg, lo, hi, w, T)) for lo, hi in seq])
    err = float(abs(center - recalculated[1]).max())
    assert err < 1e-9
    recalculated[1] = center
    return original, route, recalculated, err


def study(x, g, pay, arrays):
    A, B, R, S, Z, V = arrays
    v = np.full((1 + len(METHODS), len(pay)), np.nan)
    old = ps.rb.report("posterior_rank")["deck"]["metrics"]
    ref = ps.rb.report("route_decks")["deck"]["Earth"]["random"]
    stats, checks, labels, results = {}, {}, [], {"random": [], "block": []}
    for h, idx, groups, f, L, sd, u, r, deck, off in rr.visible(with_offsets=True):
        home = pr.gp.ap.HOME[h]
        q = np.searchsorted(pay, idx)
        cv.equal(pay[q], idx)
        cv.equal(groups, g[idx])
        position, items, gap = mixtures(h, groups, L, sd, off)
        points = [probes(a, b, row) for a, b, row in zip(L, position, items, strict=True)]
        inputs = points, position, u, r
        labels.append(deck)
        for key, split in (("random", f), ("block", (groups // 128) % 5)):
            p = held(inputs, groups, split, deck)
            results[key].append(p)
            metrics = pr.td.metrics(deck, p)
            for field in ("correct", "log_likelihood"):
                cv.equal(metrics[field][1], old[key][home][field][0])
            stats.setdefault(key, {})[home] = metrics
            print(home, key, metrics, flush=True)
        bank = rw.rd.banks(groups, L, sd, x.Destination.iloc[idx].to_numpy())
        source = L, u, r, groups, bank
        beta = rw.fold_fit(source, deck, f, ref)[0][0] if h == 0 else np.zeros(2)
        original, route, options, error = full(h, inputs, deck, source, beta)
        np.testing.assert_allclose(original, expit(V[q]), atol=1e-10, rtol=0)
        v[0, q] = V[q] if h else np.log(route / (1 - route))
        v[1:, q] = np.log(options / (1 - options))
        checks[home] = dict(
            center_error=error,
            mean_position_gap=float(gap.mean()),
            over_01=(abs(options - route) > 0.1).sum(1).tolist(),
            max_probability_gap_17_9=float(abs(options[0] - options[-1]).max()),
        )
        print(home, checks[home], flush=True)
        del inputs, points, items
    assert np.isfinite(v).all()
    passes = True
    conditional = True
    for key in stats:
        stats[key]["all"] = s = pr.td.metrics(np.concatenate(labels), np.concatenate(results[key], axis=1))
        ll, b = s["log_gain"], s["brier_reduction"]
        passes &= ll[0] > max(0, ll[3]) and b[0] > 0
        conditional &= ll[0] > ll[2] and b[0] > b[2]
        print(key, s, flush=True)
    opts = [arrays, *[(A, B, R, S, np.c_[Z[:, :-1], 0.3 * a - Z[:, -2]], a) for a in v]]
    return opts, dict(metrics=stats, checks=checks, supported=passes, beats_pooled=conditional)


def run():
    args, names, folds, current, previous, fresh, digests = ps.references()
    x, y, g, ids = args
    pay, _, original = ps.lin.design(x, g, ids)
    options, deck = study(x, g, pay, original)
    parts = pr.replay(args, pay, options, names, folds, current, previous, fresh)
    result = ps.evaluate(args, folds, names, parts, METHODS)
    old = ps.rb.report("posterior_rank")
    for name, (ref, out) in zip(names, parts, strict=True):
        assert ps.po.paired(y, slice(None), ref, out[1]) == old["primary"][name]
    vs_center = [(out[1], out[[0, 2, 3, 4]]) for _, out in parts]
    extra = ps.evaluate(args, folds, names, vs_center, (METHODS[0], *METHODS[2:]))
    result.update(
        protocol=PROTOCOL,
        sources=digests,
        panels=names,
        methods=METHODS,
        deck=deck,
        versus_center=extra,
        coverage=pr.vt.coverage(args, folds[-2], current, parts),
        limits="Known amounts from both rosters. No outcomes in position laws or deck fitting. Same bookings reused across validation panels.",
    )
    print(result["order"][METHODS[0]], result["coverage"], flush=True)
    (cv.REPORT / "conditional_rank.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
