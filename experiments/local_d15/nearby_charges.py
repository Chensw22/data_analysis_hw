"""Search-adjusted evidence for the amounts spent in other G-deck bookings."""

import json
from itertools import product
import numpy as np
from scipy.special import softmax, expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import linear_location as lin
from experiments.local_d15.previous_solo import ac, po, rn, cv


PROTOCOL = "4a00464e"
NAMES = ("posterior", "strongest", "equal", "screened")
COLUMNS = ("total", "log", "prior", "delta", "posterior", "net", "count")
RADII = (1, 2, 3, 4, 5, 8, 16)
INDEX = list(product(("all", "solo", "party"), ("P", "S", "contrast"), RADII, COLUMNS))
SEEN = INDEX.index(("party", "S", 16, "net"))


def design(x, g, ids):
    assert "Transported" not in x
    w, _ = rn.recover(x, ids)
    loc = w.CabinNumber.fillna(-1).to_numpy(int)
    side = w.Side.fillna("?").to_numpy()
    layer = w.Deck.eq("G").fillna(False).to_numpy()
    party = np.bincount(g)[g] > 1
    cell = cv.at.profiles(x, g)[0]
    i = np.flatnonzero(layer & (cell == 4))
    j = np.flatnonzero(layer & (cell < 2))
    fee = x[["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]].fillna(0).to_numpy(float)[j]
    charge = fee.sum(1)
    assert (charge > 0).all()
    pay, _, arrays = lin.design(x, g, ids)
    state = np.full((len(g), 2), np.nan)
    state[pay] = np.c_[expit(arrays[-2][:, -2] / 0.3), expit(arrays[-1])]
    a, b = state[j].T
    raw = np.c_[charge, np.log1p(charge), a, b - a, b, fee @ np.array([-1.0, 1, 1, -1, -1])]
    features = np.c_[np.nan_to_num(raw - np.nanmean(raw, axis=0)), np.ones(len(j))]
    same = (side[i, None] == side[j]) & (g[i, None] != g[j])
    gap = abs(loc[i, None] - loc[j])
    window = np.column_stack([(same & (gap <= d)) @ features for d in RADII])
    left = side[i] == "P"
    cv.equal(side[i] == "S", ~left)
    blocks = [
        (p * s)[:, None] * window
        for p, s in product((np.ones(len(i), bool), ~party[i], party[i]), (left, ~left, 2 * left - 1))
    ]
    X = np.column_stack(blocks)
    cv.equal(X.shape, (len(i), 441))
    test = []
    for k in i:
        r = (g[j] != g[k]) & (side[j] == side[k]) & (abs(loc[j] - loc[k]) <= 16)
        test.append(features[r, 5].sum() if party[k] and side[k] == "S" else 0.0)
    np.testing.assert_allclose(test, X[:, SEEN], rtol=0, atol=1e-9)
    return i, X, party[i] & ~left, len(j)


def scan(X, residual, group):
    _, order = np.unique(group, return_inverse=True)
    by_order = np.zeros((order.max() + 1, len(INDEX)))
    np.add.at(by_order, order, residual[:, None] * X)
    M = by_order / np.linalg.norm(by_order, axis=0)
    actual = M.sum(0)
    rng = np.random.default_rng(20270228)
    leaders = []
    for k in range(0, 4999, 100):
        signs = rng.choice([-1.0, 1.0], size=(min(4999 - k, 100), len(M)))
        leaders.extend(abs(signs @ M).max(1))
    leaders = np.array(leaders)
    b = abs(actual).argmax()
    return dict(
        count=len(actual),
        screened=float(actual[SEEN]),
        largest=INDEX[b],
        value=float(actual[b]),
        cutoff95=float(np.quantile(leaders, 0.95)),
        tail_screened=(1 + int((leaders >= abs(actual[SEEN])).sum())) / 5000,
        tail_max=(1 + int((leaders >= abs(actual[b])).sum())) / 5000,
    )


def predict(X, mu, y, Q):
    assert (mu > 0).all() and (mu < 1).all()
    grad = X.T @ (y - mu)
    info = (X * X).T @ (mu * (1 - mu))
    slope = grad / (16 + info)
    evidence = (grad * slope - np.log1p(info / 16)) / 2
    weights = softmax(np.r_[np.log(len(slope)), evidence])
    winner = evidence.argmax()
    output = Q @ np.column_stack([slope * weights[1:], slope / len(slope)])
    change = np.stack([output[:, 0], Q[:, winner] * slope[winner], output[:, 1], Q[:, SEEN] * slope[SEEN]])
    return change, dict(
        winner=INDEX[winner],
        winner_prob=float(weights[winner + 1]),
        null=float(weights[0]),
        screened_weight=float(weights[SEEN + 1]),
        screened_slope=float(slope[SEEN]),
    )


def panel(args, tag, f, ref, i, X):
    x, y, g, ids = args
    p = np.tile(ref, (len(NAMES), 1))
    notes = []
    # Use the same grouped inner teacher for every outer partition.
    for k, (train, query, teacher) in enumerate(rn.signed_tariff.teachers("new", x, y, g, ids, f)):
        cv.equal(train, np.flatnonzero(f != k))
        cv.equal(query, np.flatnonzero(f == k))
        assert not np.intersect1d(g[train], g[query]).size
        test = f[i] == k
        t = i[~test]
        u = np.searchsorted(train, t)
        cv.equal(train[u], t)
        d, note = predict(X[~test], teacher[u], y[t], X[test])
        p[:, i[test]] = expit(logit(ref[i[test]]) + d)
        notes.append(note)
    assert np.isfinite(p).all()
    print(tag, ((p >= 0.5) == y).sum(1) - ((ref >= 0.5) == y).sum(), flush=True)
    return (ref, p), notes


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    n = len(y)
    yy, gg, p, tags, folds, sha = po.load()
    cv.equal(y, yy)
    cv.equal(g[:n], gg)
    order = np.unique(gg, return_inverse=True)[1]
    i, X, screened, donors = design(x, g, ids)
    train = i < n
    coverage = [dict(total=int(k.sum()), screened=int(screened[k].sum())) for k in (train, ~train)]
    scale = np.sqrt(np.mean(X**2, axis=0))
    assert (scale > 0).all()
    i = i[train]
    X = X[train] / scale
    diagnostic = scan(X, y[i] - p[:, i].mean(0), g[i])
    print(coverage, diagnostic, flush=True)
    pairs = []
    audit = {}
    for name, base, f in zip(tags, p, folds, strict=True):
        pair, record = panel(args, name, f[order], base, i, X)
        pairs.append(pair)
        audit[name] = record
    metrics = cv.up.sleep_propensity.assess
    stats, first = metrics(y, gg, pairs, NAMES)
    blocks, second = metrics(y, (gg - 1) // 128, pairs, NAMES)
    common = ac.unanimous(y, g, ids, folds[-1, order], pairs, NAMES)
    for key in NAMES:
        s = stats[key]
        s["net_by_split"] = np.subtract(s["fixed"], s["harmed"]).tolist()
        s["block_net"] = blocks[key]["net"]
        s["block_log_gain"] = blocks[key]["log_gain"]
    main = stats[NAMES[0]]
    shared = common[NAMES[0]]
    passed = (
        first
        and second
        and min(main["net_by_split"] + main["by_split_log_gain"]) > 0
        and sum(shared["repaired"]) > sum(shared["broken"])
    )
    report = dict(
        protocol=PROTOCOL,
        sources=sha,
        panels=tags,
        coverage=coverage,
        donors=donors,
        scan=diagnostic,
        fits=audit,
        metrics=stats,
        common=common,
        advance=bool(passed),
        limits="All panels used in exploration. The sign reference is descriptive and does not cover earlier model searches. No held outcome enters fitting or model weighting.",
    )
    (cv.REPORT / "nearby_charges.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
