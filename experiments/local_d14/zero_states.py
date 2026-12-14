"""Estimate an Earth passenger's two-state response even with no reported charges."""

import json
import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import age_transfer as at, deck_regional as dr
from experiments.local_d14.age_transfer import up
from experiments.local_d14.roster_contrasts import FEES, REPORT, profiles, sha256

ARMS = ("joint", "flat_zero", "no_price", "single")


def design(x, g, ids):
    assert "Transported" not in x
    receipt = json.loads((REPORT / "deck_regional.json").read_text())
    assert sha256(dr.PATH) == receipt["sha256"]
    with np.load(dr.PATH) as f:
        up.equal(f["ids"], ids)
        price = f["columns"][:, 1] ** 2
    cell = profiles(x, g)[0]
    select = np.where((cell == 4) | ((cell < 2) & np.isfinite(price)))[0]
    z = x.iloc[select]
    zero = cell[select] == 4
    cost = np.nan_to_num(z[FEES].to_numpy(float)) / 1000
    up.equal(cost.sum(1) == 0, zero)
    loc = z.CabinNumber.fillna(-1).to_numpy()
    star = z.Side.eq("S").fillna(False).to_numpy(float)
    deck = z.Deck.fillna("?").to_numpy()[:, None] == np.array(list("EFG?"))
    zone = star[:, None] * np.exp(-0.5 * ((loc[:, None] - np.arange(450, 1501, 150)) / 145) ** 2)
    a = z.Age.fillna(29).to_numpy()
    age = np.eye(7)[np.digitize(a, [1, 5, 13, 18, 25, 45])]
    route = z.Destination.fillna("?").to_numpy()[:, None] == np.array(
        ["TRAPPIST-1e", "55 Cancri e", "PSO J318.5-22", "?"]
    )
    size = z.BookingSize.to_numpy()
    awake = z.CryoSleep.eq("False").fillna(False).to_numpy(float)
    common = np.c_[
        0.68 * age,
        0.22 * (a - 25) / 15,
        0.35 * z.Age.isna(),
        0.5 * route,
        0.33 * np.log(size),
        0.27 * (size == 1),
    ]
    place = np.c_[
        0.7 * deck, 0.35 * star, 1.6 * zone, 0.9 * zone * deck[:, 1, None], 0.9 * zone * deck[:, 2, None]
    ]
    retail = cost[:, 1:3].sum(1)
    personal = cost[:, [0, 3, 4]].sum(1)
    fees = np.c_[personal, retail]
    charges = np.c_[
        2 * fees, 0.65 * cost, np.log1p(10 * fees), fees / np.maximum(fees.sum(1, keepdims=True), 1e-6)
    ]
    xmat = np.c_[
        2.0 * zero,
        2.0 * ~zero,
        common,
        place,
        0.6 * zero * awake,
        charges,
        zero[:, None] * np.c_[0.6 * common, 0.45 * place, 0.24 * awake[:, None] * age],
    ]
    gate = np.c_[0.65 * zero, 0.65 * ~zero, 0.58 * common]
    prior = logit(np.where(zero, 0.15, price[select].clip(1e-6, 1 - 1e-6)))
    assert np.isfinite(xmat).all() and np.isfinite(prior).all()
    return select, zero, (xmat, gate, prior, np.zeros_like(prior))


def predict(data, zero, t, q, labels):
    X, Z, U, R = data
    values = []
    gaps = []
    for name in ARMS:
        u = U
        idx = t
        if name == "flat_zero":
            u = np.where(zero, -50.0, U)
        if name == "no_price":
            u = np.full_like(U, logit(0.15))
        if name == "single":
            idx = t[zero[t]]
        v, gap = up.pooled_states.fit(
            (X, Z, u, R),
            idx,
            q,
            labels[zero[t]] if name == "single" else labels,
            "single" if name == "single" else "conditional",
        )
        values.append(v)
        gaps.append(gap)
    return np.stack(values), gaps


def run():
    x, y, g, ids, base = at.inputs()
    n = len(y)
    rows, zero, data = design(x, g, ids)
    i = rows[zero & (rows < n)]
    assert len(i) == 1777
    native, parts, gaps, counts = [], [], [], []
    for key, p in zip(up.PANELS, base, strict=True):
        f = up.late_transfer.inputs(key, ids, g, n)[0]
        fold = np.full(len(g), -1)
        fold[:n] = f
        frow = fold[rows]
        out = np.full((len(ARMS), n), np.nan)
        gaps.append([])
        for k in np.unique(f):
            t = np.where((frow != k) & (frow >= 0))[0]
            q = np.where((frow == k) & zero)[0]
            assert not np.intersect1d(g[rows[t]], g[rows[q]]).size
            values, pars = predict(data, zero, t, q, y[rows[t]])
            gaps[-1].append(pars[:-1])
            out[:, rows[q]] = values
        up.equal(np.where(np.isfinite(out).all(0))[0], i)
        est = out[:, i]
        native.append((est[-1], est[:-1]))
        b = p[i]
        parts.append((b, np.vstack([(est + b) * 0.5, est[0]])))
        counts.append(((np.vstack([b, est]) >= 0.5) == y[i]).sum(1).tolist())
        print(key, counts[-1], flush=True)
    compare = up.sleep_propensity.assess
    basic, _ = compare(y[i], g[i], native, ARMS[:-1])
    transfer, ok = compare(y[i], g[i], parts, (*ARMS, "replace"))
    main = basic["joint"]
    result = dict(
        protocol="6ed337e7",
        panels=up.PANELS,
        arms=ARMS,
        order=["mean", "lower", "upper"],
        train=len(i),
        priced=int(((rows < n) & ~zero).sum()),
        test=int((zero & (rows >= n)).sum()),
        correct_base_then_arms=counts,
        gaps=gaps,
        vs_single=basic,
        blend=transfer,
        advance=bool(ok and main["net"][0] > 0 and main["log_gain"][0] > 0),
        limits="Overlapping development splits. The latent price for uncharged rows is a modelling assumption.",
    )
    (REPORT / "zero_states.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
