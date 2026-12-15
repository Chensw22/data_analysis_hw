"""Test a centered signal from solo G-deck neighbors on additional booking partitions."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import panel_overlap as po, adjacent_covariance as ac, restored_neighbors as rn
from experiments.local_d15.panel_overlap import cv, sc

PROTOCOL = "b5d65283"
NAMES = ("previous", "exists", "raw", "conditional", "mean", "next", "lag_two")
REPEAT = ("aligned", "block", "third", "repeat", "macro")


def features(x, g, ids):
    assert "Transported" not in x
    w, _ = rn.recover(x, ids)
    pos = w.CabinNumber.fillna(-1).to_numpy(int)
    side = w.Side.fillna("?").to_numpy()
    layer = w.Deck.eq("G").fillna(False).to_numpy(bool)
    party = np.bincount(g)[g] > 1
    empty = cv.at.profiles(x, g)[0] == 4
    target = np.flatnonzero(layer & party & empty)
    donors = np.flatnonzero(layer & ~party)
    age = np.digitize(x.Age.fillna(100).to_numpy(float), [1, 5, 13, 18, 25, 45, 95])
    route = np.unique(x.Destination.fillna("?").to_numpy(), return_inverse=True)[1]
    label = empty[donors].astype(float)
    bins = 8 * route[donors] + age[donors]
    mean = label.mean()
    expected = (np.bincount(bins, weights=label)[bins] - label + 10 * mean) / (np.bincount(bins)[bins] + 9)
    assert np.isin(side[donors], ["P", "S"]).all() and (pos[donors] >= 0).all()
    code = pos * 2 + (side == "S")
    cv.equal(len(np.unique(code[donors])), len(donors))
    lookup = np.full(code[layer].max() + 1, -1, int)
    lookup[code[donors]] = np.arange(len(donors))
    out = np.zeros((len(x), len(NAMES)))
    for offset, j in ((-1, 0), (1, 5), (-2, 6)):
        loc = code[target] + offset * 2
        found = np.where((loc >= 0) & (loc < len(lookup)), lookup[np.clip(loc, 0, len(lookup) - 1)], -1)
        # Verify with the unencoded deck/side lookup. A solo must have its own room.
        ref = {(side[i], pos[i]): i for i in np.flatnonzero(layer)}
        actual = np.array([ref.get((side[i], pos[i] + offset), -1) for i in target])
        cv.equal(found >= 0, (actual >= 0) & ~party[actual])
        dest = target[found >= 0]
        src = found[found >= 0]
        cv.equal(donors[src], actual[found >= 0])
        assert (g[dest] != g[donors[src]]).all()
        out[dest, j] = label[src] - expected[src]
        if offset == -1:
            out[dest, 1:5] = np.c_[np.ones(len(src)), label[src], expected[src], label[src] - mean]
    np.testing.assert_allclose(out[:, 0], out[:, 2] - out[:, 3], atol=1e-14, rtol=0)
    return out, side


def repeat(args, name, fold, ref, z):
    x, y, g, ids = args
    out = np.full((len(NAMES), len(y)), np.nan)
    for k, (t, q, teacher) in enumerate(rn.signed_tariff.teachers(name, x, y, g, ids, fold)):
        cv.equal(t, np.flatnonzero(fold != k))
        cv.equal(q, np.flatnonzero(fold == k))
        assert not np.intersect1d(g[t], g[q]).size
        for j, a in enumerate(z.T):
            beta = sc.fit(a[t, None], logit(teacher), y[t])
            out[j, q] = expit(logit(ref[q]) + a[q] * beta[0])
    assert np.isfinite(out).all()
    return ref, out


def contributions(pair, y, unit, side, age):
    old, alt = pair
    delta = ((alt[0] >= 0.5) == y).astype(int) - ((old >= 0.5) == y)
    per = np.bincount(unit, weights=delta)
    return dict(
        net=int(delta.sum()),
        changed_orders=len(np.unique(unit[delta != 0])),
        without_best_order=int(delta.sum() - per.max()),
        by_age=[int(delta[a].sum()) for a in (age < 13, age >= 13, np.isnan(age))],
        by_side=[int(delta[side == s].sum()) for s in ("P", "S")],
    )


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    n = len(y)
    f, final, _, hashes = sc.inputs(y, g, ids)
    z, side = features(x, g, ids)
    coverage = []
    for i in (np.arange(n), np.arange(n, len(g))):
        q = i[z[i, 1] > 0]
        coverage.append([len(q), len(np.unique(g[q]))])
    print("coverage", coverage, flush=True)
    designs = [np.broadcast_to(a[:n, None], (3, n, 1)) for a in z.T]
    parts = [sc.predict(y, g, f, final, designs, m)[0] for m in (6, 12)]
    old, _ = ac.ct.summarize(y, g, final, parts, cv.at.profiles(x, g)[0][:n] < 4, NAMES)
    cv.equal(old["previous"]["net_by_split"], [6, 7])
    consensus = ac.unanimous(y, g, ids, f, parts, NAMES)
    yy, groups, p, names, folds, sha = po.load()
    cv.equal(yy, y)
    cv.equal(groups, g[:n])
    cv.equal(hashes, sha)
    inv = np.unique(groups, return_inverse=True)[1]
    other = []
    for name in REPEAT:
        j = names.index(name)
        pair = repeat(args, name, folds[j, inv], p[j], z)
        other.append(pair)
        print(name, ((pair[1] >= 0.5) == y).sum(1) - ((pair[0] >= 0.5) == y).sum(), flush=True)
    assess = cv.up.sleep_propensity.assess
    stats, a = assess(y, g, other, NAMES)
    blocks, b = assess(y, (g - 1) // 128, other, NAMES)
    for key in NAMES:
        v = stats[key]
        v["nets"] = np.subtract(v["fixed"], v["harmed"]).tolist()
        for metric in ("net", "log_gain"):
            v["block_" + metric] = blocks[key][metric]
    main = stats[NAMES[0]]
    ok = a and b and min(main["nets"] + main["by_split_log_gain"]) >= 0
    count = {
        k: contributions(pair, y, groups, side[:n], x.Age.to_numpy(float)[:n])
        for k, pair in zip(("six", "twelve", *REPEAT), parts + other, strict=True)
    }
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        previous_solo_coverage=coverage,
        exploratory=old,
        consensus=consensus,
        replication_order=REPEAT,
        replication=stats,
        contributions=count,
        advance=bool(ok),
        limits="Adaptive exposure selection and shared passengers. Five other order partitions use inner tree calibration.",
    )
    (cv.REPORT / "previous_solo.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
