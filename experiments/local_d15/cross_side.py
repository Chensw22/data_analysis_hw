"""Transfer a port-trained adjacent-cabin coefficient to starboard with within-lane controls."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import adjacent_solo as adj
from experiments.local_d15 import nonpayer_shrinkage as ns

ARMS = ("transfer", "uniform", "same_side", "gap_two", "registered")


def fields(x, g):
    assert "Transported" not in x
    cabin = x.CabinNumber.fillna(-1).to_numpy(int)
    deck = x.Deck.eq("G").fillna(False).to_numpy(bool)
    solo = (ns.cv.at.profiles(x, g)[0] == 4) & (np.bincount(g)[g] == 1)
    features = []
    for side in ("P", "S"):
        known = deck & x.Side.eq(side).fillna(False).to_numpy(bool)
        z, adult = adj.field(x, g, side)
        order = np.argsort(g[known], kind="stable")
        positions = cabin[known][order]
        assert np.all(np.diff(positions) >= 0)
        occupied = np.unique(positions)
        alone = cabin[known & solo]
        idx = cabin[adult]
        assert len(alone) == len(np.unique(alone))
        sequence = np.zeros(len(x))
        location = np.searchsorted(occupied, idx)
        for offset in (-1, 1):
            sequence[adult] -= np.isin(location + offset, np.searchsorted(occupied, alone))
        sequence[adult] += 1
        features.append([z, adj.field(x, g, side, gap=2)[0], sequence])
    w = 1 - np.exp(-0.5 * ((idx - 950) / 150) ** 2)
    shifts = np.arange(occupied[-1] + 1)
    bank = np.bincount(alone, minlength=len(shifts))
    shifted = np.ones((len(idx), len(shifts)))
    for offset in (-1, 1):
        valid = (idx + offset >= 0) & (idx + offset < len(bank))
        shifted[valid] -= bank[(idx[valid, None] + offset - shifts) % len(bank)]
    ns.cv.equal(shifted[:, 0], z[adult])
    return np.stack(features), np.flatnonzero(adult), w, shifted


def estimate(x, y, g, ids, name, f, p, rows, signals, w, shifted):
    beta = np.full((4, len(rows)), np.nan)
    bank = np.concatenate([signals[0], signals[1, :1]])
    key = name if name != "sixfold" else "new"
    for k, (t, q, teacher) in enumerate(ns.late.signed_tariff.teachers(key, x, y, g, ids, f)):
        ns.cv.equal(t, np.flatnonzero(f != k))
        ns.cv.equal(q, np.flatnonzero(f == k))
        assert not np.intersect1d(g[t], g[q]).size
        z = bank[:, t]
        coef = z @ (y[t] - teacher) / (16 + z**2 @ (teacher * (1 - teacher)))
        beta[:, f[rows] == k] = coef[:, None]
    assert np.isfinite(beta).all()
    a, b, c = signals[1][:, rows]
    effects = np.stack([beta[0] * a * w, beta[0] * a, beta[3] * a * w, beta[1] * b * w, beta[2] * c * w])
    out = expit(logit(p[rows]) + effects)
    delta = shifted.T * (beta[0] * w)
    score = logit(p[rows]) + delta
    np.testing.assert_allclose(expit(score[0]), out[0], atol=1e-12, rtol=0)
    target = y[rows]
    count = ((score >= 0) == target).sum(1) - ((p[rows] >= 0.5) == target).sum()
    ll = (target * delta - np.logaddexp(0, score) + np.logaddexp(0, logit(p[rows]))).sum(1)
    return (p[rows], out), np.c_[count, ll], beta.mean(1).round(5).tolist()


def run():
    x, y, g, ids, p = ns.cv.at.inputs()
    signals, rows, w, shifted = fields(x, g)
    n = len(y)
    valid = rows < n
    i = rows[valid]
    parts = []
    controls = []
    coefs = {}
    for name, f, base in ns.panels(y, g, ids, p):
        part, check, coef = estimate(x, y, g, ids, name, f, base, i, signals, w[valid], shifted[valid])
        controls.append(check)
        parts.append(part)
        coefs[name] = coef
        print(name, check[0].round(3), coef, flush=True)
    score = ns.cv.up.sleep_propensity.assess
    first, ok = score(y[i], g[i], parts[:-1], ARMS)
    last, _ = score(y[i], g[i], parts[-1:], ARMS)
    null = np.mean(controls[:-1], axis=0)
    tails = (null >= null[0] - 1e-9).mean(0)
    print("shift tails", tails)
    old = np.stack([v >= 0.5 for v, _ in parts]) == y[i]
    new = np.stack([v[0] >= 0.5 for _, v in parts]) == y[i]
    result = dict(
        protocol="ffb284a2",
        train=len(i),
        test=int((~valid).sum()),
        shift_count=len(null) - 1,
        order=["mean", "lower", "upper"],
        shift_upper_tail_net_log=tails.tolist(),
        slopes=["port", "port_two", "port_registered", "starboard"],
        mean_coefficients=coefs,
        previous=first,
        sixfold=last,
        wrong_before=int((~old.any(0)).sum()),
        wrong_after=int((~new.any(0)).sum()),
        advance=bool(
            ok and np.all(tails < 0.05) and all(last["transfer"][k][0] > 0 for k in ("net", "log_gain"))
        ),
        limits="Development only. Rotations assess the alignment of the target lane, not the earlier search.",
    )
    (ns.cv.REPORT / "cross_side.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
