"""Route-conditioned evidence for price states from the deck distributions of nearby bills."""

import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import rounded_rank as rr, density_transfer as dt, track_density as td
from experiments.local_d15.density_transfer import cv, sc, lin, ct
from experiments.local_d14 import aligned_prices as ap

PROTOCOL = "b7f472e4"
NAMES = ("earth", "reversed", "mars", "both", "half")
METHODS = ("prior", "base", "joint", "within", "reverse")


def banks(group, L, s, route):
    a, b, k = ap.neighbors(group, L, s, 0.0)
    assert not (group[a] == group[b]).any()
    raw = csr_matrix((k, (a, b)), shape=(len(L), len(L)))
    same = route[a] == route[b]
    local = csr_matrix((k[same], (a[same], b[same])), shape=raw.shape)
    return raw, local


def contrast(bank, t, q, deck, prior):
    obs = np.eye(3)[deck]
    count, local = [M[q][:, t] @ obs for M in bank]
    base = (count + prior) / (1 + count.sum(1, keepdims=True))
    specific = (local + 2 * base) / (2 + local.sum(1, keepdims=True))
    return np.sqrt(specific / base)


def update(prior, cfg, T, w, lo, hi):
    def measured(v):
        return cfg["error"] * prior + (1 - cfg["error"]) * v

    lo, hi = measured(lo), measured(hi)
    low, high = [(m * T).sum(1) for m in (lo, hi)]
    delta = np.log(high / low)

    def mix(gate, a=lo, b=hi):
        return (1 - gate[:, None]) * a + gate[:, None] * b

    base = mix(w)
    adjusted = expit(logit(w) + delta)
    a, b = T * lo / low[:, None], T * hi / high[:, None]
    both = T * base
    both /= both.sum(1, keepdims=True)
    np.testing.assert_allclose(both, mix(adjusted, a, b), atol=1e-11, rtol=0)
    np.testing.assert_allclose(adjusted[:, None] * b / both, w[:, None] * hi / base, atol=1e-11, rtol=0)
    result = np.stack([mix(adjusted), base, both, mix(w, a, b), mix(expit(logit(w) - delta))])
    np.testing.assert_allclose(result.sum(2), 1.0, rtol=0, atol=1e-10)
    return delta, result


def validate(f, g, L, y, u, r, bank):
    pred = np.full((len(METHODS), len(y), 3), np.nan)
    for k in range(5):
        t, q = np.flatnonzero(f != k), np.flatnonzero(f == k)
        assert not np.intersect1d(g[t], g[q]).size
        prior, cfg, w, obs = rr.fit(t, L, y[t], u, r)
        T = contrast(bank, t, q, y[t], prior)
        mix = np.r_[w[t], w[q]]
        lo, hi = rr.tracks(L[t], L[q], mix, obs, prior, cfg)
        _, pred[:, q] = update(prior, cfg, T, w[q], lo, hi)
        np.testing.assert_allclose(
            pred[1, q], rr.predict(L[t], L[q], mix, obs, prior, cfg), atol=1e-11, rtol=0
        )
    assert (pred > 0).all()
    report = td.metrics(y, pred)
    print("deck", report["correct"], report["log_gain"], report["brier_reduction"], flush=True)
    return report


def offset(L, deck, prior, cfg, w, T):
    j = np.argsort(L, kind="stable")
    idx = np.argsort(j)
    p = w[j]
    obs = (1 - cfg["error"]) * np.eye(3)[deck[j]] + cfg["error"] * prior[deck[j], None]
    keep = np.r_[0.0, np.exp(-np.diff(L[j]) / cfg["width"])]
    emit = (1 - p[:, None, None]) * obs[:, :, None] + p[:, None, None] * obs[:, None, :]
    pre = rr.dp.scan(emit, keep, prior)
    post = rr.dp.scan(emit[::-1], np.r_[0.0, keep[:0:-1]], prior)[::-1]
    state = (pre * post / np.outer(prior, prior))[idx]
    state /= state.sum((1, 2), keepdims=True)
    lo, hi = state.sum(2), state.sum(1)
    delta, rows = update(prior, cfg, T, w, lo, hi)
    like = cfg["error"] * prior[deck] + (1 - cfg["error"]) * hi[np.arange(len(j)), deck]
    posterior = w * like / rows[1, np.arange(len(j)), deck]
    return delta, posterior


def design(x, g, pay, arrays):
    A, B, R, S, Z, V = arrays
    config = json.loads((rr.dp.REPORT / "deck_calibration.json").read_text())["settings"]
    old = Z[:, -2] / 0.3
    move = np.zeros((2, len(pay)))
    checks = {}
    passed = True
    seen = np.zeros(len(pay), bool)
    for h, idx, groups, f, L, s, u, r, y in rr.visible():
        cv.equal(groups, g[idx])
        q = np.searchsorted(pay, idx)
        cv.equal(pay[q], idx)
        assert not seen[q].any()
        seen[q] = True
        route = x.Destination.iloc[idx]
        assert route.notna().all()
        bank = banks(groups, L, s, route.to_numpy())
        checks[ap.HOME[h]] = summary = {}
        for name, parts in (("random", f), ("block", (groups // 128) % 5)):
            report = validate(parts, groups, L, y, u, r, bank)
            summary[name] = report
            if h == 0:
                passed &= min(report[k][0] for k in ("log_gain", "brier_reduction")) > 0
        cfg = config[h]
        prior = np.bincount(y) / len(y)
        w = expit(u + cfg["bias"] + cfg["scale"] * r)
        t = np.arange(len(y))
        change, base = offset(L, y, prior, cfg, w, contrast(bank, t, t, y, prior))
        for a, b in [(w, old[q]), (base, V[q])]:
            np.testing.assert_allclose(a.clip(1e-6, 1 - 1e-6), expit(b), atol=1e-10, rtol=0)
        move[h, q] = change
        diff = abs(expit(V[q] + change) - expit(V[q]))
        summary["full"] = dict(
            n=len(q), mean=float(diff.mean()), over_01=int((diff > 0.1).sum()), maximum=float(diff.max())
        )
        print(ap.HOME[h], summary["full"], flush=True)
    assert seen.all()
    earth, mars = move

    def shift(d):
        return A, B, R, S, np.c_[Z[:, :-2], 0.3 * (old + d), Z[:, -1]], V + d

    return [arrays, *[shift(d) for d in (earth, -earth, mars, earth + mars, earth / 2)]], checks, passed


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    pay, _, arrays = lin.design(x, g, ids)
    options, details, passed = design(x, g, pay, arrays)
    f, final, _, hashes = sc.inputs(y, g, ids)
    out = [dt.assess(args, pay, options, f % m, ref) for m, ref in zip((6, 12), final[1:], strict=True)]
    cv.equal(out[0][2], out[1][2])
    i = out[0][2]
    stats, ok = ct.summarize(y, g, final, [s[0] for s in out], np.isin(np.arange(len(y)), i), NAMES)
    native, _ = cv.up.sleep_propensity.assess(y[i], g[i], [s[1] for s in out], NAMES)
    for rec in native.values():
        rec["net_by_split"] = np.subtract(rec["fixed"], rec["harmed"]).tolist()
    keep = passed and ok and min(native["earth"]["net_by_split"] + native["earth"]["by_split_log_gain"]) > 0
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        methods=METHODS,
        deck=details,
        deck_passed=passed,
        native=native,
        stats=stats,
        advance=bool(keep),
        limits="Route effect selected through visible deck reconstruction. Held deck experiments do not imply better transport inference. The two transport panels share development outcomes.",
    )
    (cv.REPORT / "route_decks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
