"""Assess matched-track reversals on the historical replay and on verified test predictions."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import bill_transfer as bt, matched_tracks as mt
from experiments.local_d15.track_probit import lin, cv
from experiments.local_d15.vote_effects import bootstrap

PROTOCOL = "efd4ea3d"
NAMES = ("agreement", "full", "up", "down")


def changed(pay, arrays, material, t, q, g, labels):
    assert len(t) == len(labels) and not np.intersect1d(g[t], g[q]).size
    a = np.flatnonzero(np.isin(pay, t))
    b = np.flatnonzero(np.isin(pay, q))
    ix = np.searchsorted(t, pay[a])
    cv.equal(t[ix], pay[a])
    params = lin.coefficients(a, mt.tp.EMPTY, arrays, labels[ix], mt.tp.EMPTY, "separate")
    prob, _ = mt.compare(np.concatenate(params), material, a, labels[ix], b)
    before, new, half = prob[:3] >= 0.5
    moved = before != new
    agree = moved & (new == half)
    flags = np.stack([agree, moved, agree & new, agree & ~new])
    return pay[b], new, flags


def replay(args, context, classify=changed, rules=NAMES):
    x, y, g, ids = args
    pay = context[0]
    model = bt.choice.m
    predict, _, valid, _ = model.u.setup(*args)
    cv.equal(pay, np.flatnonzero(valid))
    starts, people, _ = model.history_parts(*args, predict, valid, bt.starts)
    results = []
    for k, ((local, history, paid), i) in enumerate(zip(starts, people, strict=True)):
        t, q = bt.same_vote.get_rows(f"fold{k}")
        with np.load(cv.up.CACHE / f"same_vote_fold{k}.npz") as z:
            np.testing.assert_allclose(paid, z["ranked"], rtol=0, atol=1e-10)
        rows, alt, flags = classify(*context, t, q, g, y[t])
        cv.equal(i, rows)
        j = np.searchsorted(q, i)
        cv.equal(q[j], i)
        ref = history[:, j] >= 0.5
        flips = flags[:, None, :] & (alt != ref)
        correct = alt == y[i]
        delta = np.where(correct, 1, -1) * flips
        local_taken = flags & (alt == (local[j] >= 0.5))
        results.append((i, flags, delta, local_taken, np.where(correct, 1, -1) * flags))
        print(k, len(i), flags.sum(1), flush=True)
    i, flags, delta, taken, native = [np.concatenate(z, axis=-1) for z in zip(*results, strict=True)]
    assert len(i) == len(np.unique(i)) == 3191
    low = delta.min(1)
    amount = x.TotalPaid.to_numpy(float)[i]
    bands = np.floor(np.log(amount) / np.log(1.02)).astype(int)
    ci = bootstrap(g[i], low)
    money = bootstrap(bands, low)
    report = {}
    for h, name in enumerate(rules):
        report[name] = dict(
            eligible=int(flags[h].sum()),
            native=int(native[h].sum()),
            local_covered=int(taken[h].sum()),
            vote_changes=(delta[h] != 0).sum(1).tolist(),
            vote_net=delta[h].sum(1).tolist(),
            fixed_both=int((low[h] > 0).sum()),
            harmed_either=int((low[h] < 0).sum()),
            range=[int(low[h].sum()), int(delta[h].max(0).sum())],
            order_ci=ci[h].tolist(),
            price_ci=money[h].tolist(),
        )
        print(name, report[name], flush=True)
    return report


def coverage(args, context, classify=changed, rules=NAMES):
    _, y, g, ids = args
    n = len(y)
    t, q = np.arange(n), np.arange(n, len(g))
    idx, alt, flags = classify(*context, t, q, g, y)
    assert len(idx) == 1598
    with np.load(cv.up.CACHE / "upward_prices.npz") as z:
        cv.equal(z["ids"], ids)
        local = z["aligned"][idx] >= 0.5
    names, best = bt.choice.scored()
    cv.equal(names, ids[q])
    incumbent = best[idx - n] >= 0.5
    report = {}
    for name, mask in zip(rules, flags, strict=True):
        flip = mask & (incumbent != alt)
        report[name] = dict(
            changed=int(mask.sum()),
            already_best=int((mask & ~flip).sum()),
            local_covered=int((mask & (local == alt)).sum()),
            remaining=int(flip.sum()),
            up=int((flip & alt).sum()),
            down=int((flip & ~alt).sum()),
            orders=int(len(np.unique(g[idx[flip]]))),
        )
    print(report, flush=True)
    return report


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    pay, _, arrays = lin.design(x, g, ids)
    context = pay, arrays, mt.tp.context(g, pay, arrays)
    old = replay(args, context)
    test = coverage(args, context)
    main = old[NAMES[0]]
    passed = main["order_ci"][0] > 0 and main["price_ci"][0] > 0 and test[NAMES[0]]["remaining"] > 0
    report = dict(
        protocol=PROTOCOL,
        matched=mt.PROTOCOL,
        incumbent="59879182",
        train=3191,
        uncovered=9,
        eligible_test=1598,
        historical=old,
        test=test,
        advance=passed,
        limits="Vote bounds hold only given the replayed continuous paths and the 3191 covered passengers. Test checks compare decisions only, without outcomes.",
    )
    (cv.REPORT / "track_replay.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
