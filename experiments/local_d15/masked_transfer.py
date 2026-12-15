"""Evaluate recovered positions on two blinded tree folds and a global model holdout."""

import json
import sys
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import integrated_location as loc, cabin_masks as mask
from experiments.local_d15.cabin_masks import trees, cv
from experiments.local_d15.proper_scores import rb, po
from experiments.local_d14.calibration_average import uncertainty

NAMES = ("integrated", "down_only", "up_only", "direct", "mirror", "distant")


def read(x, y, g, ids):
    info = rb.report("cabin_masks")
    assert info["protocol"] == mask.PROTOCOL and info["restricted"] == mask.RESTRICTED
    assert cv.b.sha256(mask.CACHE) == info["sha256"]
    with np.load(mask.CACHE) as z:
        cv.equal(ids, z["ids"])
        cv.equal(z["folds"], mask.splits(g, len(y)))
        masks = z["masked"] if info["allow_restricted"] else z["masked"][:, :1]
        for m in masks.reshape(-1, len(y)):
            row = np.flatnonzero(m != "")
            parts = x.iloc[row]
            direct = parts.Deck + "/" + parts.CabinNumber.astype(int).astype(str) + "/" + parts.Side
            cv.equal(direct.to_numpy(), m[row])
        return z["folds"], masks, z["previous"], z["actual"], info


def tree_data(x, g, ids):
    missing = x.copy()
    for k in ("Deck", "Side", "CabinNumber"):
        missing[k] = missing[k].mask(np.ones(len(x), bool))
    index = np.stack([cv.at.profiles(z, g)[0] for z in (missing, x)])
    a = trees.table(ids, frame=pd.concat([missing, x], ignore_index=True)).reshape(2, len(x), -1)
    cv.equal(a[1], trees.table(ids, frame=x))
    return np.concatenate([a, np.eye(6)[index]], axis=2)


def blind_pairs(data, y, g, ids, f, files):
    pred = np.full((2, len(y)), np.nan)
    for k in np.unique(f):
        t, q = np.flatnonzero(f != k), np.flatnonzero(f == k)
        assert not np.intersect1d(g[t], g[q]).size
        if data is not None:
            width = data.shape[-1]
            model = trees.model(data[::-1, t].reshape(-1, width), np.tile(y[t], 2), 1401)
            pred[:, q] = expit(trees.prediction(model, data[:, q].reshape(-1, width)).reshape(2, -1))
        else:
            responses = []
            for seed in cv.b.SEEDS:
                path = mask.OUT / f"{k}_{seed}.npz"
                with np.load(path) as z:
                    for field, val in dict(
                        q=q, t=t, ids=ids[q], labels=y[t], seed=seed, weights=cv.b.WEIGHT
                    ).items():
                        cv.equal(z[field], val)
                    responses.append(np.stack([z["masked"], z["original"]]))
                    files[path.name] = dict(sha256=cv.b.sha256(path), peak=int(z["peak"]))
            pred[:, q] = np.mean(responses, axis=0)
    assert ((pred > 0) & (pred < 1)).all()
    return pred


def transfer(data, y, g, fold, pair, m):
    X, lookup, group, known, _, w, bump = data
    blind, direct = pair
    result = np.tile(blind, (len(NAMES), 1))
    matched = (m != "") & known[: len(y)]
    for k in np.unique(fold):
        t = np.flatnonzero((fold != k) & known[: len(y)])
        query = np.flatnonzero(fold == k)
        assert not np.intersect1d(g[t], g[query]).size
        theta = loc.po.estimate(X[t], y[t])
        coef = lookup @ theta[-3:]
        # A donor cannot come from the held-out fold, even as an unlabelled location.
        allowed = known.copy()
        allowed[query] = False
        for j in range(4):
            q = np.flatnonzero((fold == k) & matched & (group[: len(y)] == j))
            src = allowed & (group == j)
            assert not np.intersect1d(g[src], g[query]).size
            d = coef[j]
            for start in range(0, len(q), 96):
                a = q[start : start + 96]
                z = loc.integrate(np.broadcast_to(w[src], (len(a), src.sum())), np.full(len(a), d), blind[a])
                result[0, a] = expit(z + d * w[a])
                result[1, a] = np.minimum(blind[a], result[0, a])
                result[2, a] = np.maximum(blind[a], result[0, a])
                result[3, a] = direct[a]
                result[4, a] = expit(z + d * (bump[a] - w[a]))
                result[5, a] = expit(logit(blind[a]) + d * w[a])
    assert ((result > 0) & (result < 1)).all()
    np.testing.assert_allclose(result[0] - blind, result[1] + result[2] - 2 * blind, atol=1e-12, rtol=0)
    return result, matched


def comparison(y, idx, ref, out):
    rows = np.flatnonzero(idx)
    return {name: po.paired(y, rows, ref, v) for name, v in zip(NAMES, out, strict=True)}


def evaluate(args, geometry, fold, pair, masks, prior):
    _, y, g, _ = args
    ref = pair[0]
    result, active = transfer(geometry, y, g, fold, pair, masks[-1])
    unpaid = geometry[2][: len(y)] % 2 == 0
    base = (masks[0] != "") & active
    extra = active & ~base
    main = base & unpaid
    assert not (main & extra).any()
    summary = {}
    for key, idx in (
        ("unpaid", main),
        ("paid", base & ~unpaid),
        ("new_unpaid", main & ~prior),
        ("added_unpaid", extra & unpaid),
        ("added_paid", extra & ~unpaid),
    ):
        summary[key] = dict(
            n=int(idx.sum()), orders=len(np.unique(g[: len(y)][idx])), **comparison(y, idx, ref, result)
        )
    for low, high, label in ((0.5, 0.6, "near_cut"), (0.5, 1.0, "all")):
        down = main & (ref >= low) & (ref < high) & (result[0] < 0.5)
        summary["down_" + label] = po.paired(y, down, ref, result[0])
    moved = main & (ref < 0.5) & (result[0] >= 0.5)
    summary["up"] = po.paired(y, moved, ref, result[0])
    passed = True
    for name, units in (("order", g[: len(y)]), ("block", (g[: len(y)] - 1) // 128)):
        metrics = uncertainty(units[main], y[main], ref[None, main], result[:3, None, main])
        summary[name] = {
            k: dict(net=a.tolist(), log_gain=b.tolist()) for k, (a, b) in zip(NAMES[:3], metrics, strict=True)
        }
        passed &= bool((metrics[0, :, 1] > 0).all())
    down = summary["unpaid"]["down_only"]
    summary["pass_primary"] = passed
    summary["pass_down"] = down["net"] > 0 and down["log_gain"] > 0
    for field in ("net", "log_gain"):
        s = summary["unpaid"]
        assert abs(s["integrated"][field] - s["down_only"][field] - s["up_only"][field]) < 2e-5
    print(
        {k: summary["unpaid"][k] for k in ("n", "integrated", "direct", "down_only")},
        summary["down_near_cut"],
        flush=True,
    )
    return summary


def run(causilo):
    args = cv.b.load_manifest()
    x, y, g, ids = args
    folds, masks, prior, _, info = read(*args)
    geometry = loc.design(x, g, ids, len(y))
    data = None if causilo else tree_data(x, g, ids)
    files = {}
    details = {}
    for name, f, m in zip(mask.NAMES, folds, masks, strict=True):
        if causilo and name != "new":
            continue
        pair = blind_pairs(data, y, g, ids, f, files)
        missing = x.Deck.isna().to_numpy()[: len(y)]
        np.testing.assert_allclose(pair[0, missing], pair[1, missing], rtol=0, atol=1e-5)
        details[name] = evaluate(args, geometry, f, pair, m, prior)
    tag = "global" if causilo else "tree"
    passed = all(a["pass_primary"] and a["pass_down"] for a in details.values())
    payload = dict(
        protocol=mask.PROTOCOL,
        masks=info["sha256"],
        model=tag,
        files=files,
        panels=details,
        passed=passed,
        limits="Paired blinded and originally registered predictions. Artificial omissions do not test the full combination on real gaps.",
    )
    if causilo:
        old = rb.report("masked_tree")
        assert old["protocol"] == mask.PROTOCOL and old["masks"] == info["sha256"]
        payload["both_passed"] = passed and old["passed"]
    (cv.REPORT / f"masked_{tag}.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run("--global" in sys.argv)
