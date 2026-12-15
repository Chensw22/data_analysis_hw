"""Estimate a short-range logit correction only from pairs held out together."""

import json
import numpy as np
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from experiments.cabin_party_d14.worker import eligible
from experiments.local_d15.full_roster import cv, sc, rn, booking3_eval
from experiments.fmixed_d14.run import inner_teacher

NAMES = ("joint", "reverse", "apart", "one", "four_five")
RANGES = ((2, 3), (1,), (4, 5))


def geometry(x, g):
    assert "Transported" not in x
    use = eligible(x)
    pos = x.CabinNumber.to_numpy(float)
    side = x.Side.fillna("?").to_numpy()
    cab = {}
    for i in np.flatnonzero(use):
        key = (side[i], int(pos[i]))
        assert cab.setdefault(key, g[i]) == g[i]
    assert len(cab) == len(set(cab.values()))
    links = []
    for ds in RANGES:
        left, right = np.array(
            [(k, cab[s, c + d]) for (s, c), k in cab.items() for d in ds if (s, c + d) in cab]
        ).T
        assert np.all(left < right)
        links.append((left, right))
    return use, links


def aggregate(order, used, d, m):
    k = order[used]
    return np.bincount(k, weights=d[used], minlength=m) / np.maximum(1, np.bincount(k, minlength=m))


def summary(y, g, use, p, f, link):
    m = int(g.max() + 1)
    split = np.full(m, -1)
    split[g] = f
    cv.equal(split[g], f)
    d = aggregate(g, use, y - p, m)
    a, b = link
    good = (split[a] >= 0) & (split[b] >= 0)
    result = {}
    for key, mask in (("joint", split[a] == split[b]), ("apart", split[a] != split[b])):
        k = mask & good
        u, v = d[a[k]], d[b[k]]
        result[key] = dict(
            pairs=len(u),
            correlation=round(float(np.corrcoef(u, v)[0, 1]), 6),
            product=round(float(u @ v / len(u)), 6),
        )
    return result


def fit(groups, train, query, labels, teacher, state):
    use, links = state
    assert labels.shape == train.shape == teacher.shape
    m = int(groups.max() + 1)
    g = groups[train]
    assert not np.intersect1d(g, groups[query]).size
    fold = np.full(m, -1)
    for k, (known, held) in enumerate(
        GroupKFold(3, shuffle=True, random_state=20261214).split(train, groups=g)
    ):
        assert not np.intersect1d(g[known], g[held]).size
        assert (fold[g[held]] < 0).all()
        fold[g[held]] = k
    assert (fold[g] >= 0).all() and (fold[groups[query]] == -1).all()
    d = aggregate(g, use[train], labels - teacher, m)
    v = aggregate(g, use[train], teacher * (1 - teacher), m)
    assert not d[fold < 0].any() and not v[fold < 0].any()
    coefs = []

    def update(link, joint=True):
        a, b = link
        keep = (fold[a] >= 0) & (fold[b] >= 0) & ((fold[a] == fold[b]) == joint)
        i, j = a[keep], b[keep]
        beta = (d[i] @ d[j]) / (16 + v[i] @ v[j])
        coefs.append((len(i), round(float(beta), 8)))
        total = np.bincount(a, weights=d[b], minlength=m) + np.bincount(b, weights=d[a], minlength=m)
        return beta * total[groups[query]] * use[query]

    main = update(links[0])
    return np.stack([main, -main, update(links[0], False), update(links[1]), update(links[2])]), coefs


def panel(args, state, f, base):
    x, y, g, ids = args
    n = len(y)
    d = np.full((len(NAMES), n), np.nan)
    coeff = []
    for k, (t, q, teacher) in enumerate(rn.signed_tariff.teachers("new", x, y, g, ids, f)):
        cv.equal(t, np.flatnonzero(f != k))
        cv.equal(q, np.flatnonzero(f == k))
        d[:, q], fitlog = fit(g, t, q, y[t], teacher, state)
        coeff.append(fitlog)
    assert np.isfinite(d).all() and not d[:, ~state[0][:n]].any()
    p = np.where(d == 0, base, expit(logit(base) + d))
    corr = summary(y, g[:n], state[0][:n], base, f, state[1][0])
    print(int(f.max() + 1), corr, "slope", np.mean(np.array(coeff)[:, :, 1], 0).round(4), flush=True)
    return (base, p), dict(observed=corr, training=coeff, changed=(d != 0).sum(1).tolist())


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    assert booking3_eval.inner_teacher is inner_teacher
    fold, final, _, hashes = sc.inputs(y, g, ids)
    state = geometry(x, g)
    pairs = []
    logs = {}
    for count, p in zip([6, 12], final[1:], strict=True):
        pair, logs[count] = panel(args, state, fold % count, p)
        pairs.append(pair)
    metrics, ok = cv.up.sleep_propensity.assess(y, g, pairs, NAMES)
    blocks, ok2 = cv.up.sleep_propensity.assess(y, (g - 1) // 128, pairs, NAMES)
    wrong = ~((final[1:] >= 0.5) == y).any(0)
    for j, key in enumerate(NAMES):
        p = np.stack([v[j] for _, v in pairs])
        good = (p >= 0.5) == y
        r = metrics[key]
        cv.equal(good.sum(1) - [7497, 7496], np.subtract(r["fixed"], r["harmed"]))
        r.update(
            correct=good.sum(1).tolist(),
            common_rescued_both=int((wrong & good.all(0)).sum()),
            block_net=blocks[key]["net"],
            block_log=blocks[key]["log_gain"],
        )
        print(key, r["correct"], r["by_split_log_gain"])
    r = metrics["joint"]
    m = state[0]
    report = dict(
        protocol="370f4599",
        sources=hashes,
        eligible=[int(m[: len(y)].sum()), int(m[len(y) :].sum())],
        coefficient_names=["joint", "apart", "one", "four_five"],
        columns=["pairs", "beta"],
        panels=logs,
        results=metrics,
        advance=bool(
            ok and ok2 and min(np.subtract(r["fixed"], r["harmed"])) > 0 and min(r["by_split_log_gain"]) > 0
        ),
        limits="The lag was explored previously. Both splits reuse development outcomes. Only the added term uses training residuals from jointly held pairs. No test outcomes.",
    )
    (cv.REPORT / "joint_cabins.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
