"""Calibrate the full predictions using a fare posterior computed without outcome labels."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import deck_process as d, age_transfer as at
from experiments.local_d14.deck_process import REPORT, up
from experiments.local_d14.roster_contrasts import FEES

ARMS = ("posterior", "prior", "deck_only", "linear", "random", "retail", "personal")


def signals(x, g):
    assert "Transported" not in x
    rows, _, arrays, _ = d.j.design(x, g)
    data = list(d.layouts(x, g, rows))
    params = d.calibrate(data, arrays)
    _, _, u, Q = arrays
    w = np.zeros(len(rows))
    for (k, *_), cfg in zip(data, params, strict=True):
        w[k] = expit(u[k] + cfg["bias"] + Q[k] * cfg["scale"])
    ctx = d.context(data, len(rows), params)
    ll, post = d.partition(ctx, 1 - w, w)
    np.testing.assert_allclose(ll, sum(c["ll"] for c in params), atol=1e-7, rtol=0)
    control = [(k, p, m, seq[2:]) for k, p, m, seq in data]
    shuffled = d.partition(d.context(control, len(rows), params), 1 - w, w)[1]
    k = np.flatnonzero(w > 0)
    i = rows[k]
    fees = x[FEES].to_numpy(float)[i]
    retail = fees[:, 1:3].sum(1) >= fees[:, [0, 3, 4]].sum(1)
    z = np.zeros((len(ARMS), len(x)))
    a = np.sqrt(post[k]) - np.sqrt(0.1)
    b = np.sqrt(w[k]) - np.sqrt(0.1)
    z[:, i] = [a, b, a - b, post[k] - 0.1, np.sqrt(shuffled[k]) - np.sqrt(0.1), a * retail, a * ~retail]
    return z, params


def train(z, t, y, teacher):
    assert y.shape == teacher.shape == t.shape
    x = z[:, t]
    return x @ (y - teacher) / (16 + (x * x) @ (teacher * (1 - teacher)))


def panel(key, p, x, y, g, ids, z):
    fold, inputs = up.source(key, x, y, g, ids)
    delta = np.zeros((len(z), len(y)))
    scores = []
    for k, (t, q, tr) in enumerate(at.blocks(x, y, g, ids, key)):
        up.equal(q, np.where(fold == k)[0])
        beta = train(z, t, y[t], tr)
        scores.append(beta)
        delta[:, q] = beta[:, None] * z[:, q]

    def adjust(base):
        return np.where(delta == 0, base, expit(logit(base) + delta))

    return (p, adjust(p)), (inputs[0], adjust(inputs[0])), scores


def summarize(y, g, parts):
    score = up.sleep_propensity.assess
    main, ok = score(y, g, parts, ARMS)
    extra, _ = score(y, g, [(v[1], v[:1]) for _, v in parts], ("vs_prior",))
    return dict(metrics=main, **extra, overlap=d.j.overlap(y, parts)), bool(
        ok and all(extra["vs_prior"][k][0] > 0 for k in ("net", "log_gain"))
    )


def apply_test(y, g, ids, z):
    n = len(y)
    t, q, tr = next(at.signed_tariff.latent_price.inner(g, n, ids, "full"))
    up.equal(t, np.arange(n))
    up.equal(q, np.arange(n, len(g)))
    assert not np.intersect1d(g[t], g[q]).size
    beta = train(z, t, y, tr)
    delta = z[:, q] * beta[:, None]
    with np.load(up.CACHE / "upward_prices.npz") as f:
        p = f["aligned"][n:]
        up.equal(ids, f["ids"])
        for key in up.PANELS:
            up.equal(p, f[key][n:])
    names, best = up.late_stable.scored()
    up.equal(names, ids[q])
    proposal = expit(logit(p) + delta)
    consistent, moved = d.j.agreement(p, proposal, best)
    local = (proposal >= 0.5) != (p >= 0.5)
    changed = (moved >= 0.5) != (best >= 0.5)
    both = (consistent >= 0.5) != (best >= 0.5)
    up.equal(local & changed, both)
    print("local, official, both", local.sum(1), changed.sum(1), both.sum(1))
    return dict(
        coef=beta.round(5).tolist(),
        local=local.sum(1).tolist(),
        scored=changed.sum(1).tolist(),
        both=both.sum(1).tolist(),
        both_ids=names[both[0]].tolist(),
        scored_up=(changed[0] & (best < 0.5)).sum().item(),
    )


def run():
    x, y, g, ids, base = at.inputs()
    z, params = signals(x, g)
    n = len(y)
    assert np.count_nonzero(z[0, :n]) == 3200
    loc, prox, coef = zip(
        *(panel(k, p, x, y, g, ids, z) for k, p in zip(up.PANELS, base, strict=True)), strict=True
    )
    local, first = summarize(y, g, loc)
    proxy, second = summarize(y, g, prox)
    test = apply_test(y, g, ids, z)
    out = dict(
        protocol="f015b0ad",
        panels=up.PANELS,
        arms=ARMS,
        order=["mean", "lower", "upper"],
        settings=params,
        local=local,
        proxy=proxy,
        test=test,
        coef=np.concatenate(coef).round(5).tolist(),
        advance=first and second,
        limits="Development errors informed the contrast. The six partitions share outcomes. Historical proxy initialized with ranked. Actual reference retained only for the test comparison.",
    )
    print(np.mean(np.concatenate(coef), axis=0))
    (REPORT / "deck_calibration.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
