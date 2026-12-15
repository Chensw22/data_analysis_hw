"""Boost registration effects inside a fixed two-state probit on whole held bookings."""

import json
import lightgbm as lgb
import numpy as np
from scipy.special import expit, logit, ndtr
from threadpoolctl import threadpool_limits
from experiments.local_d15 import joint_peak as jp
from experiments.local_d15.joint_peak import ct, cv, sc, lin, tw, ss

PROTOCOL = "1143dd6f"
NAMES = ("index", "separate", "paid", "nonpayer", "odds", "gate")
NPAID = 3200


def design(x, g):
    assert "Transported" not in x
    age = x.Age.to_numpy(float)
    num = x.CabinNumber.to_numpy(float)
    side = x.Side.eq("S").fillna(False).to_numpy(float)
    deck = x.Deck.fillna("?").to_numpy()
    route = x.Destination.fillna("?").to_numpy()
    sleep = x.CryoSleep.eq("True").fillna(False).to_numpy(float)
    pay = x.TotalPaid.fillna(0).to_numpy(float) > 0
    size = np.bincount(g)[g]

    def other(a):
        return np.bincount(g, weights=a)[g] - a

    return np.c_[
        age,
        num,
        side,
        np.where(side, num, -num),
        g,
        size,
        x.Age.groupby(g).transform("min"),
        x.Age.groupby(g).transform("max"),
        x.Age.groupby(g).transform("mean"),
        deck[:, None] == np.array(list("DEFG")),
        route[:, None] == np.array(["TRAPPIST-1e", "55 Cancri e", "PSO J318.5-22"]),
        x.HomePlanet.eq("Mars").fillna(False).to_numpy(float),
        sleep,
        pay,
        x.CryoSleep.isna(),
        x.VIP.eq("True").fillna(False).to_numpy(float),
        other(sleep),
        other(pay),
        other(age < 13),
        other(age >= 18),
    ]


def start(t, y, arrays):
    A, B, R, S, Z, V = arrays
    a = t[t < NPAID]
    b = t[t >= NPAID] - NPAID
    beta, d, e, h = lin.coefficients(a, jp.EMPTY, arrays, y[t < NPAID], jp.EMPTY, "separate")
    u, v = jp.independent(B[b], S[b], y[t >= NPAID])
    x = A[:NPAID] @ beta + R[:NPAID] @ d
    z = B[:1777] @ u + S[:1777] @ v
    w = V[:NPAID] + Z[:NPAID] @ e
    return np.stack([np.r_[x, z], np.r_[x + 3 * h[0], z], np.r_[w, np.full(len(z), -np.inf)]])


def response(value, parameters, mode):
    a, b, g = parameters
    if mode == "index":
        a, b = a + value, b + value
    if mode == "gate":
        g = g + value
    w = expit(g)
    low, high = ndtr(a), ndtr(b)
    p = (1 - w) * low + w * high
    if mode == "odds":
        p = expit(logit(np.clip(p, 1e-14, 1 - 1e-14)) + value)
        return p, p * (1 - p)
    if mode == "gate":
        return p, (high - low) * w * (1 - w)
    density = ((1 - w) * np.exp(-0.5 * a * a) + w * np.exp(-0.5 * b * b)) / np.sqrt(2 * np.pi)
    return p, density


def derivative(value, params, y, mode):
    p, d = response(value, params, mode)
    r = d / np.maximum(p * (1 - p), 1e-15)
    return (p - y) * r, d * r


def boost(X, t, q, y, parameters, mode="index"):
    D = parameters[:, t]

    def objective(value, data):
        return derivative(value, D, data.get_label(), mode)

    params = dict(
        objective=objective,
        num_leaves=8,
        max_depth=3,
        min_data_in_leaf=40,
        learning_rate=0.05,
        lambda_l2=16,
        verbosity=-1,
        num_threads=1,
        force_col_wise=True,
        deterministic=True,
    )
    model = lgb.train(params, lgb.Dataset(X[t], label=y), num_boost_round=64)
    change = model.predict(X[q], raw_score=True, num_threads=1)
    return response(change, parameters[:, q], mode)[0]


def panel(X, idx, arrays, f, labels, g):
    y = labels[idx]
    out = np.full((len(NAMES) + 1, len(idx)), np.nan)
    for k in np.unique(f):
        t = np.flatnonzero(f[idx] != k)
        q = np.flatnonzero(f[idx] == k)
        assert not np.intersect1d(g[idx[t]], g[idx[q]]).size
        params = start(t, y[t], arrays)
        before = response(0, params[:, q], "index")[0]
        out[:, q] = before
        out[0, q] = boost(X, t, q, y[t], params)
        for group in (0, 1):
            train = t[(t >= NPAID) == group]
            ask = q[(q >= NPAID) == group]
            out[1, ask] = boost(X, train, ask, y[train], params)
            out[2 + group, ask] = out[0, ask]
            if group == 0:
                out[5, ask] = boost(X, train, ask, y[train], params, "gate")
        out[4, q] = boost(X, t, q, y[t], params, "odds")
    return out


def combine(out, idx, ref, bill):
    assert np.isfinite(out).all()
    paid, zero = idx[:NPAID], idx[NPAID:]
    old = out[-1]
    np.testing.assert_allclose(old[:NPAID], bill[paid], rtol=0, atol=1e-10)
    models = np.tile(ref, (len(out) - 1, 1))
    models[:, paid] += 0.25 * (out[:-1, :NPAID] - old[:NPAID])
    shift = logit(np.clip(out[:, NPAID:], 1e-12, 1 - 1e-12))
    models[:, zero] = expit(logit(ref[zero]) + 0.25 * (shift[:-1] - shift[-1]))
    assert ((models > 0) & (models < 1)).all()
    np.testing.assert_allclose(models[0] - ref, (models[2] - ref) + (models[3] - ref), atol=1e-12)
    native = np.clip(out, 1e-12, 1 - 1e-12)
    return (ref, models), (native[-1], native[:-1])


def evaluate(forecast, names):
    args = cv.b.load_manifest()
    x, y, g, ids = args
    f, final, _, hashes = sc.inputs(y, g, ids)
    pay, zero, arrays = lin.design(x, g, ids)
    n = len(y)
    idx = np.r_[pay[pay < n], zero[zero < n]]
    cv.equal([len(pay[pay < n]), len(idx)], [NPAID, 4977])
    X = design(x, g)[idx]
    prior = json.loads((cv.REPORT / "joint_peak.json").read_text())
    assert prior["sources"] == hashes
    full, native = [], []
    for count, ref in zip((6, 12), final[1:], strict=True):
        if count == 6:
            _, bill = ss.extras(*args, f % count)
        else:
            with np.load(tw.OUT / "replay.npz") as z:
                bill = z["bill_estimate"]
        raw = forecast(X, idx, arrays, f % count, y, g)
        print(count, ((raw >= 0.5) == y[idx]).sum(1), flush=True)
        a, b = combine(raw, idx, ref, bill)
        score = ((b[0][NPAID:] >= 0.5) == y[idx[NPAID:]]).sum()
        cv.equal(score, prior["native"][str(count)]["nonpayer"]["correct"][0])
        full.append(a)
        native.append(b)
    stats, ok = ct.summarize(y, g, final, full, np.isin(np.arange(n), idx[:NPAID]), names)
    detail, _ = cv.up.sleep_propensity.assess(y[idx], g[idx], native, names)
    for r in detail.values():
        r["net_by_split"] = np.subtract(r["fixed"], r["harmed"]).tolist()
    passed = ok and min(detail[names[0]]["net_by_split"] + detail[names[0]]["by_split_log_gain"]) > 0
    return hashes, stats, detail, passed


def run():
    hashes, stats, detail, passed = evaluate(panel, NAMES)
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        stats=stats,
        native=detail,
        lightgbm=lgb.__version__,
        advance=bool(passed),
        limits="The unanimous misses motivated the experiment. No correctness masks or prior votes enter the fits. Both splits use the same outcomes.",
    )
    (cv.REPORT / "registration_boost.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
