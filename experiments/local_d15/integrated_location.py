"""Invert a location-marginal probability, then use a uniquely recovered cabin."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import proper_scores as ps, profile_odds as po

PROTOCOL = "95a96e52"
NAMES = ("integrated", "half", "up_only", "paid", "nonpayer", "distant", "mirror")
cv = ps.cv


def design(x, g, ids, n):
    fixed, exact = po.rn.recover(x, ids)
    _, _, base, _, _ = po.design(x, g, ids)
    deck = fixed.Deck.fillna("?").to_numpy()
    selected = np.isin(deck, ["F", "G"])
    fees = x[po.FEES].to_numpy(float)
    amounts = np.nan_to_num(fees)
    paid = amounts.sum(1) > 0
    group = 2 * (deck == "G").astype(int) + paid
    known = selected & ~exact
    target = selected & exact
    pos = fixed.CabinNumber.fillna(-1).to_numpy(float)
    bump = np.exp(-0.5 * ((pos - 950) / 150) ** 2)
    right = fixed.Side.eq("S").fillna(False).to_numpy(bool)
    w = right * bump
    cv.equal(w[selected], po.registration(fixed, g)[1][selected, 0] / 2)
    assert x.Deck.notna().to_numpy()[known].all() and x.Deck.isna().to_numpy()[target].all()
    cv.equal(
        [target.sum(), (target[:n] & (w[:n] > 0.1)).sum(), (target[n:] & (w[n:] > 0.1)).sum()], [150, 15, 14]
    )
    planet = pd.get_dummies(x.HomePlanet, dummy_na=True, dtype=float).to_numpy()
    controls = np.c_[
        base,
        0.4 * np.log(x.BookingSize.to_numpy(float)),
        0.8 * planet,
        0.7 * np.eye(4)[group],
        amounts / 500,
        0.12 * np.log1p(amounts),
        0.3 * np.isnan(fees),
    ]
    lookup = np.array([[3.0, float(j // 2 * 2 - 1), float(j % 2 * 2 - 1)] for j in range(4)])
    X = np.c_[controls, w[:, None] * lookup[group]]
    return X, lookup, group, known, target, w, bump


def integrate(scores, delta, ref):
    # Rows index recipients. NaN marks a member of the recipient's own booking.
    valid = np.isfinite(scores)
    assert valid.any(1).all()
    weights = valid / valid.sum(1, keepdims=True)
    term = np.nan_to_num(scores) * delta[:, None]
    lo = logit(ref) - np.max(term, axis=1)
    hi = logit(ref) - np.min(term, axis=1)

    def average(a):
        return np.sum(weights * expit(a[:, None] + term), axis=1)

    for _ in range(46):
        middle = 0.5 * (lo + hi)
        below = average(middle) < ref
        lo = np.where(below, middle, lo)
        hi = np.where(below, hi, middle)
    a = 0.5 * (lo + hi)
    np.testing.assert_allclose(average(a), ref, atol=1e-12, rtol=0)
    return a


def panel(data, y, g, ref, splits, offset=0):
    X, lookup, group, known, target, w, bump = data
    out = np.tile(ref, (len(NAMES), 1))
    idx = offset + np.flatnonzero(target[offset : offset + len(ref)])
    coefs = []
    assigned = np.zeros(len(ref), int)
    slope = np.full(len(ref), np.nan)
    for fit, query in splits:
        t = fit[known[fit]]
        q = offset + query
        assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
        beta = po.estimate(X[t], y[t])
        effect = lookup @ beta[-lookup.shape[1] :]
        selected = q[target[q]]
        slope[selected - offset] = effect[group[selected]]
        assigned[selected - offset] += 1
        coefs.append(effect.round(6).tolist())
    cv.equal(assigned, target[offset : offset + len(ref)].astype(int))
    for h in range(4):
        ask = idx[group[idx] == h]
        if not len(ask):
            continue
        j = ask - offset
        pool = np.flatnonzero(known & (group == h))
        donor = np.where(g[ask, None] != g[pool], w[pool], np.nan)
        a = integrate(donor, slope[j], ref[j])
        new = a + slope[j] * w[ask]
        out[0, j] = expit(new)
        out[1, j] = expit(0.5 * (new + logit(ref[j])))
        out[2, j] = np.maximum(ref[j], out[0, j])
        out[3 if h % 2 else 4, j] = out[0, j]
        out[5, j] = expit(logit(ref[j]) + slope[j] * w[ask])
        out[6, j] = expit(a + slope[j] * (bump[ask] - w[ask]))
    assert ((out > 0) & (out < 1)).all()
    cv.equal(out[0], np.where(group[offset : offset + len(ref)] % 2 == 1, out[3], out[4]))
    return out, coefs


def run():
    args, panels, folds, current, _, _, sources = ps.references()
    x, y, g, ids = args
    n = len(y)
    data = design(x, g, ids, n)
    _, _, group, _, target, w, _ = data
    parts = []
    coef = {}
    details = {}
    for name, f, ref in zip(panels, folds, current, strict=True):
        splits = ((np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f))
        out, coef[name] = panel(data, y, g, ref, splits)
        parts.append((ref, out))
        details[name] = {
            k: ps.po.paired(y, m[:n], ref, out[0])
            for k, m in (("near", target & (w > 0.1)), ("far", target & (w <= 0.1)))
        }
        print(name, ps.po.paired(y, target[:n], ref, out[0]), flush=True)
    stats = ps.evaluate(args, folds, panels, parts, NAMES)
    r = ps.rb.report("route_europa")
    assert r["sha256"] == sources["route_europa"]
    with np.load(ps.rb.ev.ROOT / r["cache"]) as z:
        cv.equal(z["ids"], ids)
        ref = z["full"]
    out, coef["full"] = panel(data, y, g, ref, [(np.arange(n), np.arange(len(ref)))], n)
    up = (out >= 0.5) & (ref < 0.5)
    down = (out < 0.5) & (ref >= 0.5)
    changed = (up | down)[0]
    formal = dict(
        up=up.sum(1).tolist(),
        down=down.sum(1).tolist(),
        near=int((changed & (w[n:] > 0.1)).sum()),
        by_group=np.bincount(group[n:][changed], minlength=4).tolist(),
    )
    counts = [
        np.bincount(h[t], minlength=4).tolist() for h, t in ((group[:n], target[:n]), (group[n:], target[n:]))
    ]
    stats.update(
        protocol=PROTOCOL,
        methods=NAMES,
        sources=sources,
        panels=panels,
        formal=formal,
        detail=details,
        groups=["F_unpaid", "F_paid", "G_unpaid", "G_paid"],
        counts=counts,
        coefs=coef,
        advance=bool(stats["advance"] and changed.any()),
        limits="Only known positions enter the location distribution. Unique cabin recovery depends on allocation assumptions. Shared development labels.",
    )
    print(formal, flush=True)
    (cv.REPORT / "integrated_location.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
