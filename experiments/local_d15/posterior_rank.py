"""Estimate continuous bill positions on a shared fare grid with the target booking removed."""

import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import grid_prices as gp, proper_scores as ps, vertical_transfer as vt

rw, cv = ps.rw, ps.cv
rr, td = rw.rr, rw.td
PROTOCOL = "c9c9e82c"
NAMES = ("posterior", "half", "reverse", "shuffle")
METHODS = (NAMES[0], "base", *NAMES[1:])


def grid(h, groups, z, w, rng):
    peak, rate = gp.ap.PEAK[h], (0.1, 0.05)[h]
    scale = np.hypot(w, 0.15)
    seed = gp.basis(z, w, peak, 0.1, smooth=True)
    obs = gp.basis(z, scale, peak, 0.1)
    orders, index = np.unique(groups, return_inverse=True)
    f = (rng.permutation(len(orders)) % 4)[index]
    for k in range(4):
        t, q = f != k, f == k
        assert not np.intersect1d(groups[t], groups[q]).size
        mass, active = gp.learn(z, t, peak, rate, seed, obs, return_mass=True)
        support = np.flatnonzero(active) * 0.1 + 4000
        pair = []
        for offs, prob, mat in zip((0, peak), (1 - rate, rate), obs, strict=True):
            loc = z[q] - offs
            broad = np.exp(-0.5 * ((loc - z[t].mean()) / 700) ** 2) / (700 * np.sqrt(2 * np.pi))
            pair.append((prob, loc, broad * 0.05 / 0.95, mat[q][:, active]))
        yield q, mass, support, pair


def shifts(h, groups, z, w):
    peak, rate = gp.ap.PEAK[h], (0.1, 0.05)[h]
    scale = np.hypot(w, 0.15)
    delta = np.full(len(z), np.nan)
    check = 0.0
    rng = np.random.default_rng(gp.pt.SEED + h)
    for q, mass, support, pair in grid(h, groups, z, w, rng):
        numerator = np.zeros(q.sum())
        den = np.zeros(q.sum())
        base = np.zeros(q.sum())
        for prob, loc, broad, m in pair:
            pdf = m @ mass
            numerator += prob * (m @ (mass * support) - pdf * loc)
            den += prob * pdf
            base += prob * broad
        delta[q] = (w[q] / scale[q]) ** 2 * numerator / (den + base)
        # Independent dense check on the largest shifts. The broad component leaves the amount alone.
        for j in np.argsort(abs(delta[q]))[-3:]:
            i = np.flatnonzero(q)[j]
            d = np.r_[support, support + peak] - z[i]
            p = (
                np.r_[(1 - rate) * mass, rate * mass]
                * np.exp(-0.5 * (d / scale[i]) ** 2)
                / (np.sqrt(2 * np.pi) * scale[i])
            )
            expected = (p @ d) / (p.sum() + base[j]) * (w[i] / scale[i]) ** 2
            check = max(check, float(abs(expected - delta[i])))
    assert check < 1e-8 and np.isfinite(delta).all()
    shuffled = delta.copy()
    for j in np.array_split(np.argsort(w, kind="stable"), 10):
        shuffled[j] = rng.permutation(delta[j])
    return np.stack([delta, np.zeros(len(z)), 0.5 * delta, -delta, shuffled]), check


def mask_deck(g, f, positions, u, r, deck):
    pred = np.full((len(positions), len(g), 3), np.nan)
    for k in range(5):
        t, q = np.flatnonzero(f != k), np.flatnonzero(f == k)
        assert not np.intersect1d(g[t], g[q]).size
        for j, values in enumerate(positions):
            prior, cfg, w, obs = rr.fit(t, values, deck[t], u, r)
            pred[j, q] = rr.predict(values[t], values[q], np.r_[w[t], w[q]], obs, prior, cfg)
    np.testing.assert_allclose(pred.sum(2), 1, atol=1e-10, rtol=0)
    assert (pred > 0).all()
    return pred


def position_test():
    old = ps.rb.report("route_decks")["deck"]
    stats = {"random": {}, "block": {}}
    checks, cache, labels = {}, [], []
    outputs = {key: [] for key in stats}
    for h, idx, groups, f, L, sd, u, r, deck, off in rr.visible(with_offsets=True):
        home = gp.ap.HOME[h]
        delta, error = shifts(h, groups, L - off, sd)
        values = L + delta
        cache.append((h, idx, groups, f, values, sd, u, r, deck))
        labels.append(deck)
        ranks = np.argsort(np.argsort(values, axis=1, kind="stable"), axis=1)
        checks[home] = dict(
            max_abs_error=error,
            mean_abs=float(abs(delta[0]).mean()),
            rank_changed=(ranks != ranks[1]).sum(1).tolist(),
            over_1sd=int((abs(delta[0]) > sd).sum()),
        )
        for key, split in (("random", f), ("block", (groups // 128) % 5)):
            pred = mask_deck(groups, split, values, u, r, deck)
            outputs[key].append(pred)
            stats[key][home] = s = td.metrics(deck, pred)
            for name in ("correct", "log_likelihood"):
                cv.equal(s[name][1], old[home][key][name][1])
            print(home, key, s, flush=True)
    passed = True
    for key in stats:
        stats[key]["all"] = s = td.metrics(np.concatenate(labels), np.concatenate(outputs[key], axis=1))
        ll = s["log_gain"]
        passed &= ll[0] > max(0, ll[-1], ll[-2]) and s["brier_reduction"][0] > 0
        print(key, s, flush=True)
    return cache, dict(metrics=stats, methods=METHODS, checks=checks, supported=passed)


def variants(cache, x, g, pay, original):
    A, B, R, S, Z, V = original
    gate = np.full((len(METHODS), len(pay)), np.nan)
    ref = ps.rb.report("route_decks")["deck"]["Earth"]["random"]
    for h, idx, groups, f, values, sd, u, r, deck in cache:
        cv.equal(groups, g[idx])
        q = np.searchsorted(pay, idx)
        cv.equal(pay[q], idx)
        bank = rw.rd.banks(groups, values[1], sd, x.Destination.iloc[idx].to_numpy())
        source = values[1], u, r, groups, bank
        beta = rw.fold_fit(source, deck, f, ref)[0][0] if h == 0 else np.zeros(2)
        for j, amount in enumerate(values):
            tab = rw.full((amount, *source[1:]), deck, home=h)

            def observed(b):
                return rw.likelihood(b, tab)[1][np.arange(len(deck)), deck].clip(1e-6, 1 - 1e-6)

            if j == 1:
                np.testing.assert_allclose(observed(np.zeros(2)), expit(V[q]), atol=1e-10, rtol=0)
            p = observed(beta)
            gate[j, q] = V[q] if h == 1 and j == 1 else np.log(p / (1 - p))
    assert np.isfinite(gate).all()
    diff = abs(expit(gate) - expit(gate[1]))

    def option(v):
        return A, B, R, S, np.c_[Z[:, :-1], 0.3 * v - Z[:, -2]], v

    gates = dict(changed_over_01=(diff > 0.1).sum(1).tolist(), mean_abs=diff.mean(1).round(7).tolist())
    return [original, option(gate[1]), *[option(gate[j]) for j in (0, 2, 3, 4)]], gates


def evaluate(args, pay, options):
    x, y, g, _ = args
    data, bank, rows, service = ps.pc.inputs(x, g)
    cv.equal(bank, pay)
    rows = rows[rows < len(y)]
    partial = ps.pc.partial_design(x, g, data, pay, rows, service)
    active = np.flatnonzero(pay < len(y))
    paid = np.sort(np.r_[pay[active], rows])
    assert len(paid) == 3568

    def panel(f):
        out = np.full((len(options), len(y)), np.nan)
        for k in np.unique(f):
            t, q = active[f[pay[active]] != k], active[f[pay[active]] == k]
            ask = f[rows] == k
            assert not np.intersect1d(g[pay[t]], g[: len(y)][f == k]).size
            for j, d in enumerate(options):
                params = ps.lin.coefficients(t, ps.EMPTY, d, y[pay[t]], ps.EMPTY, "separate")
                main, extra = ps.pc.predict(params, d, q, partial, ask, np.full(len(rows), np.nan))
                out[j, pay[q]], out[j, rows[ask]] = main, extra[0]
        assert np.isfinite(out[:, paid]).all()
        return out[:, paid]

    return panel, paid


def replay(args, pay, options, names, folds, current, previous, fresh):
    y = args[1]
    panel, paid = evaluate(args, pay, options)
    parts = []
    for name, f, ref, before in zip(names, folds, current, previous, strict=True):
        old, route, *new = panel(f)
        np.testing.assert_allclose(before[paid] + 0.25 * (route - old), ref[paid], atol=1e-12, rtol=0)
        if name == "fresh":
            cv.equal(route, fresh[paid])
        out = np.tile(ref, (len(options) - 2, 1))
        out[:, paid] += 0.25 * (np.stack(new) - route)
        assert ((out > 0) & (out < 1)).all()
        parts.append((ref, out))
        print(name, ps.po.paired(y, slice(None), ref, out[0]), flush=True)
    return parts


def run():
    cache, deck = position_test()
    args, names, folds, current, previous, fresh, digests = ps.references()
    x, y, g, ids = args
    pay, _, original = ps.lin.design(x, g, ids)
    options, gates = variants(cache, x, g, pay, original)
    parts = replay(args, pay, options, names, folds, current, previous, fresh)
    result = ps.evaluate(args, folds, names, parts, NAMES)
    result.update(
        protocol=PROTOCOL,
        sources=digests,
        panels=names,
        methods=NAMES,
        deck=deck,
        gates=gates,
        coverage=vt.coverage(args, folds[-2], current, parts),
        limits="Shared development labels. All location fields removed for price priors of covered orders. Consensus checked only after predictions.",
    )
    print(result["order"][NAMES[0]], result["coverage"], flush=True)
    (cv.REPORT / "posterior_rank.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
