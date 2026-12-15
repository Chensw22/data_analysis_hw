"""Carry the individual price-state update onto each held booking and both test forecasts."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import (
    europa_booking as eb,
    europa_transfer as et,
    panel_overlap as po,
    adjacent_covariance as ac,
    full_roster as fr,
)

PROTOCOL = "63cd754b"
MODES = ("individual", "quarter", "fixed", "uniform", "blend")
equal = np.testing.assert_array_equal


def inputs(args):
    x, y, g, ids = args
    stats, ok, (index, orders, w, z) = eb.decks()
    prev = json.loads((et.cv.REPORT / "europa_booking.json").read_text())
    assert ok and prev["deck"] == stats
    i, h, arrays = et.sp.design(x, g, ids)
    equal(i[h == 2], index)
    equal(g[index], orders)
    np.testing.assert_allclose(expit(arrays[-1][h == 2]), w, rtol=0, atol=1e-12)
    designs = []
    for k in (1, 2, 0):
        V = arrays[-1].copy()
        V[h == 2] += z[k]
        designs.append((*arrays[:-1], V))
    return i, h, designs, prev["transport"]


def estimate(designs, t, q, labels):
    assert len(t) == len(labels) and not np.intersect1d(t, q).size
    preds = []
    for j, data in enumerate(designs):
        _, theta = et.sp.fit([a[t] for a in data], labels)
        views = [a[q] for a in data]
        preds.append(et.prob(theta, views))
        if j == 0:
            base = theta
        if j == 1:
            frozen = et.prob(base, views)
    return np.stack([*preds, frozen])


def apply(p, z):
    before, after, group, fixed = z
    prior, one, both, static = z.clip(1e-7, 1 - 1e-7)
    delta = logit(np.stack([one, static, both])) - logit(prior)
    shift = np.stack([delta[0], 0.25 * delta[0], *delta[1:]])
    assert ((0 <= p) & (p <= 1)).all() and np.isfinite(shift).all()
    raw = expit(logit(p) + shift)

    def ratio(v):
        return v / (1 - v)

    mult = ratio(np.stack([one, static, both])) / ratio(prior)
    left = p * np.stack([mult[0], mult[0] ** 0.25, *mult[1:]])
    equal(raw >= 0.5, left >= 1 - p)
    np.testing.assert_allclose(raw, left / (1 - p + left), rtol=0, atol=1e-12)
    return np.vstack([raw, 0.75 * p + 0.25 * after])


def roster(ids, idx, z):
    names, best = fr.four_choice.scored()
    equal(names, ids)
    assert fr.cv.b.sha256(fr.CACHE) == json.loads((et.cv.REPORT / "full_roster.json").read_text())["sha256"]
    with np.load(fr.CACHE) as a:
        equal(names, a["ids"])
        p = a["combined"]
    output = {}
    for key, ref in (("combined", p), ("official", best)):
        before = ref[idx] >= 0.5
        new = apply(ref[idx], z) >= 0.5
        output[key] = dict(up=(new & ~before).sum(1).tolist(), down=(~new & before).sum(1).tolist())
    return output


def panel(i, designs, inside, query, fold, g, y):
    target = i[query]
    n = len(y)
    pred = np.full((4, len(query)), np.nan)
    for k in np.unique(fold):
        t = inside[fold[i[inside]] != k]
        q = np.flatnonzero(fold[target] == k)
        assert not np.intersect1d(g[i[t]], g[:n][fold == k]).size
        pred[:, q] = estimate(designs, t, query[q], y[i[t]])
    return pred


def run():
    args = et.cv.b.load_manifest()
    x, y, g, ids = args
    n = len(y)
    i, h, designs, prior = inputs(args)
    yy, gg, p, names, folds, sha = po.load()
    equal(y, yy)
    equal(g[:n], gg)
    inv = np.unique(gg, return_inverse=True)[1]
    inside = np.flatnonzero(i < n)
    query = np.flatnonzero((i < n) & (h == 2))
    target = i[query]
    test = np.flatnonzero((i >= n) & (h == 2))
    equal([len(query), len(test)], [944, 420])
    parts = []
    native = []
    for name, f, ref in zip(names, folds, p, strict=True):
        fold = f[inv]
        pred = panel(i, designs, inside, query, fold, g, y)
        result = np.tile(ref, (len(MODES), 1))
        result[:, target] = apply(ref[target], pred)
        parts.append((ref, result))
        native.append((pred[0], pred[[1, 3, 2]]))
        print(name, ((result >= 0.5) == y).sum(1) - ((ref >= 0.5) == y).sum(), flush=True)

    def score(pairs, truth, group, modes):
        out = et.cv.up.sleep_propensity.assess(truth, group, pairs, modes)[0]
        for v in out.values():
            v["net_by_split"] = np.subtract(v["fixed"], v["harmed"]).tolist()
        return out

    order = score(parts, y, gg, MODES)
    block = score(parts, y, (gg - 1) // 128, MODES)
    direct = score(native, y[target], gg[target], ("individual", "fixed", "uniform"))
    for a, b in (
        (order["blend"], prior["stats"]["individual"]),
        (direct["individual"], prior["native"]["individual"]),
        (direct["uniform"], prior["native"]["uniform"]),
    ):
        for key in ("fixed", "harmed", "by_split_log_gain"):
            equal(a[key][-2:], b[key])
    votes = ac.unanimous(y, g, ids, folds[-1, inv], parts[-2:], MODES)
    assert not np.intersect1d(g[i[inside]], g[i[test]]).size
    official = roster(ids[n:], i[test] - n, estimate(designs, inside, test, y[i[inside]]))
    print(official, flush=True)
    stats = order["individual"]
    c = votes["individual"]
    ok = (
        min(stats["net_by_split"][-2:] + stats["by_split_log_gain"][-2:]) > 0
        and min(np.subtract(c["repaired"], c["broken"])) > 0
        and min(a["individual"][k][1] for a in (order, block) for k in ("net", "log_gain")) > 0
        and sum(count[0] for count in official["official"].values()) > 0
    )
    out = dict(
        protocol=PROTOCOL,
        sources=sha,
        panels=names,
        order=MODES,
        orders=order,
        blocks=block,
        native=direct,
        consensus=votes,
        test=official,
        advance=bool(ok),
        limits="Adaptive experiments on repeated booking splits. Test changes compare only predicted decisions.",
    )
    (et.cv.REPORT / "europa_delta.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
