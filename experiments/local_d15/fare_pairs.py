"""Condition fare-state probabilities on a single random reference with matching price."""

import json
import numpy as np
from scipy.special import expit, ndtr, log_ndtr
from threadpoolctl import threadpool_limits
from experiments.local_d14 import aligned_prices as ap
from experiments.local_d15 import spending_power as sp, track_probit as tp
from experiments.local_d15.track_probit import cv, ct, sc, lin

PROTOCOL = "fd41e15a"
NAMES = ("direct", "same", "different", "raw", "aligned", "reverse", "earth_mars", "europa", "plain")


def neighbors(x, g, idx, home):
    order = np.full(len(g), -1)
    order[idx] = np.arange(len(idx))
    deck = x.Deck.to_numpy()[idx]
    assert not x.Deck.iloc[idx].isna().any()
    edges = []
    for h, i, L, s, a, r, _ in ap.inputs(x, g):
        if h > home.max():
            break
        j = order[i]
        keep = j >= 0
        pos = j[keep]
        cv.equal(np.sort(pos), np.flatnonzero(home == h))
        points = []
        for v in (L, L - ap.AGE[h, a] - ap.ROUTE[h, r]):
            a0, b0, k = ap.neighbors(g[i[keep]], v[keep], s[keep], 0.0)
            src, dst = pos[a0], pos[b0]
            assert not (g[idx[src]] == g[idx[dst]]).any()
            points.append((src, dst, k, deck[src] == deck[dst]))
        edges.append(points)
    return edges


def scores(t, labels, D, A):
    # D holds the pooled curve. Use its coefficients only for Europa.
    _, theta = sp.fit([a[t] for a in D], labels)
    lo, hi, u, _ = sp.parts(theta, D)
    j = t < 3200
    b, d, e, gap = lin.coefficients(t[j], tp.EMPTY, A, labels[j], tp.EMPTY, "separate")
    X, _, R, _, Z, V = A
    lo[:3200] = X[:3200] @ b + R[:3200] @ d
    hi[:3200] = lo[:3200] + 3 * gap[0]
    u[:3200] = V[:3200] + Z[:3200] @ e
    return lo, hi, u


def adjust(t, q, labels, params, edges):
    lo, hi, u = params
    w = expit(u)
    act = np.zeros(len(w), bool)
    act[q] = True
    signs = 2.0 * labels - 1
    shift = np.full(len(w), np.nan)
    shift[t] = expit(u[t] + log_ndtr(signs * hi[t]) - log_ndtr(signs * lo[t])) - w[t]
    pred = np.tile(w, (len(NAMES), 1))
    for h, bank in enumerate(edges):
        for kind, (src, dst, kernel, agreement) in enumerate(bank):
            take = act[src] & ~act[dst]
            i, j, k, same = (v[take] for v in (src, dst, kernel, agreement))
            # Cov(H_i,H_j) / Var(H_j) at the upper and lower Frechet bounds.
            a, b = w[i], w[j]
            c, d = expit(-u[i]), expit(-u[j])
            pos = np.minimum(a / b, c / d)
            neg = -np.minimum(a / d, c / b)
            dev = shift[j] * np.where(same, pos, neg)

            def move(k, diff):
                def sums(v):
                    return np.bincount(i, weights=v, minlength=len(w))

                return sums(k * diff) / (1 + sums(k))

            delta = move(k, dev)
            pred[3 + kind] += delta
            if kind == int(h == 2):
                pred[0] += delta
                pred[1] += move(k * same, dev)
                pred[2] += move(k * ~same, dev)
                pred[5] += move(k, shift[j] * np.where(same, neg, pos))
                pred[6 + int(h == 2)] += delta
    np.testing.assert_allclose(pred[0] - w, (pred[6] - w) + (pred[7] - w), atol=1e-13)
    assert pred.min() >= -1e-12 and pred.max() <= 1 + 1e-12
    a, b = ndtr(lo[q]), ndtr(hi[q])
    return a + pred[:, q] * (b - a)


def panel(y, g, f, ref, idx, h, D, A, edges):
    out = np.full((len(NAMES), len(idx)), np.nan)
    for k in np.unique(f):
        t = np.flatnonzero(f[idx] != k)
        q = np.flatnonzero(f[idx] == k)
        assert not np.intersect1d(g[idx[t]], g[idx[q]]).size
        params = scores(t, y[idx[t]], D, A)
        out[:, q] = adjust(t, q, y[idx[t]], params, edges)
    assert np.isfinite(out).all()
    target = ref[idx].copy()
    if f.max() == 11:
        with np.load(tp.tw.OUT / "replay.npz") as z:
            np.testing.assert_allclose(z["bill_estimate"][idx[:3200]], out[-1, :3200], atol=1e-10, rtol=0)
    target[:3200] = (target[:3200] - 0.25 * out[-1, :3200]) / 0.75
    assert np.all((target > 0) & (target < 1))
    all_rows = np.tile(ref, (len(NAMES), 1))
    all_rows[:, idx] = 0.75 * target + 0.25 * out
    cv.equal(all_rows[-1, idx[:3200]] >= 0.5, ref[idx[:3200]] >= 0.5)
    native = np.clip(out, 1e-12, 1 - 1e-12)
    by_planet = {}
    for j, key in enumerate(ap.HOME):
        a = idx[h == j]
        before = (ref[a] >= 0.5) == y[a]
        after = (all_rows[:, a] >= 0.5) == y[a]
        by_planet[key] = (after.astype(int) - before).sum(1).tolist()
    print(len(np.unique(f)), by_planet, flush=True)
    return (ref, all_rows), (native[-1], native[:-1]), by_planet


def run():
    x, y, g, ids = cv.b.load_manifest()
    f, final, _, hashes = sc.inputs(y, g, ids)
    rows, home, arrays = sp.design(x, g, ids)
    mask = rows < len(y)
    idx, h = rows[mask], home[mask]
    cv.equal(np.bincount(h), [2403, 797, 944])
    D = [a[mask] for a in arrays]
    pay, _, A = lin.design(x, g, ids)
    cv.equal(idx[:3200], pay[pay < len(y)])
    edges = neighbors(x, g, idx, h)
    full, native, breakdown = [], [], {}
    for count, ref in zip((6, 12), final[1:], strict=True):
        p, n, breakdown[count] = panel(y, g, f % count, ref, idx, h, D, A, edges)
        full.append(p)
        native.append(n)
    stats, ok = ct.summarize(y, g, final, full, np.isin(np.arange(len(y)), idx), NAMES)
    old = json.loads((cv.REPORT / "europa_transfer.json").read_text())
    assert stats["plain"] == old["stats"]["plain"]

    def diff(pairs):
        r, _ = cv.up.sleep_propensity.assess(y[idx], g[idx], pairs, NAMES[:-1])
        for v in r.values():
            v["net_by_split"] = np.subtract(v["fixed"], v["harmed"]).tolist()
        return r

    changes = diff([(o[-1, idx], o[:-1, idx]) for _, o in full])
    base = diff(native)
    passed = ok and all(
        min(r["direct"][k]) > 0 for r in (base, changes) for k in ("net_by_split", "by_split_log_gain")
    )
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        names=NAMES,
        by_planet=breakdown,
        stats=stats,
        vs_plain=changes,
        native=base,
        advance=bool(passed),
        limits="Each pair is a separate hypothesis, not a joint distribution over all latent states. Both validation splits reuse outcomes.",
    )
    (cv.REPORT / "fare_pairs.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
