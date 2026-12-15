"""Hold the 44 proposed upgrades fixed and charge any loss of support from an earlier reference."""

import json
import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import other_down as od, other_missing as om, roster_shift as rs
from experiments.local_d15.other_down import ev, me, equal, kv, sv

PROTOCOL = "55a1c273"
OUT = me.OUT.parent / PROTOCOL


def reference(args):
    _, y, _, ids = args
    result = np.zeros(len(y), bool)
    for k in range(5):
        t, q = sv.get_rows(f"fold{k}")
        vote = me.mf.forecasts(k, ids, t, q, y[t]) >= 0.5
        with np.load(ev.OUT / f"stage{k}.npz") as z:
            equal(z["t"], t)
            s = len(q)
            equal(z["u"][:s], q)
            result[q] = ev.decision(logit(z["first"][:s]), vote, z["stages"][:, :s], z["inner"][:, :, :s])
    return result


def compare(g, fold, cell, chosen, truth, early, targets):
    # Columns are successes under both references, errors, and withheld successes.
    n = len(truth)
    i = np.flatnonzero(chosen)
    group = np.searchsorted(od.CELLS, cell[i])
    equal(np.array(od.CELLS)[group], cell[i])
    mat = np.zeros((n, len(od.CELLS), 3), int)
    col = np.where(truth[i], 2 * early[i].astype(int), 1)
    mat[i, group, col] = 1
    flat = mat.reshape(n, -1)
    total = mat.sum(0)
    by_fold = np.zeros((5, len(od.CELLS), 3), int)
    np.add.at(by_fold, fold[i], mat[i])
    equal(by_fold.sum(0), total)
    rng = np.random.default_rng(rs.SEED)
    resampled = [rs.samples(flat, unit, rng) for unit in (g, (g - 1) // 128)]
    data = np.vstack([total[None], total - by_fold, *[v.reshape(-1, len(od.CELLS), 3) for v in resampled]])
    good, bad, neutral = data.transpose(2, 0, 1)
    m, c = targets.T
    denom = good + bad + neutral
    main = rs.lower(np.stack([good + neutral, bad], axis=2), m, c)
    # Remove excluded rows from fixes first, then neutral cases and finally errors.
    charged = np.maximum(0, m * good / np.maximum(denom, 1) - (m - c)) - np.minimum(
        c, m * bad / np.maximum(denom, 1)
    )
    charged = np.where(denom, charged, -c)
    assert (charged <= main + 1e-10).all()

    def stats(z):
        p = z[0]
        net = z.sum(1)
        bounds = np.quantile(net[6:].reshape(2, rs.DRAWS), [0.025, 0.975], axis=1).T
        stable = total.sum(1) > 2
        return dict(
            by_group=p.round(5).tolist(),
            point=float(net[0]),
            without_largest=float(net[0] - max(p)),
            without_small_gain=float(p[stable].sum() + np.minimum(p[~stable], 0).sum()),
            leave_one_fold_out=net[1:6].round(5).tolist(),
            booking=bounds[0].tolist(),
            blocks=bounds[1].tolist(),
        )

    primary, penalty = stats(main), stats(charged)
    plain = np.stack((good + neutral, bad), axis=2)
    verification = rs.evaluate(plain, np.arange(len(c)), targets)
    for k in ("point", "without_largest", "leave_one_fold_out", "booking"):
        np.testing.assert_allclose(primary[k], verification[k], atol=1.1e-4, rtol=0)
    np.testing.assert_allclose(primary["blocks"], verification["block"], atol=1e-4, rtol=0)
    minimum = min(
        primary["booking"][0],
        primary["blocks"][0],
        *primary["leave_one_fold_out"],
        primary["without_largest"],
        primary["without_small_gain"],
        penalty["booking"][0],
        penalty["blocks"][0],
    )
    return dict(train=total.tolist(), test=targets.tolist(), main=primary, early=penalty), bool(minimum > 0)


def protected(args, cell, live):
    from experiments.local_d14 import four_vote as four

    _, y, _, ids = args
    n = len(y)
    predict, reg, valid, _ = four.u.setup(*args)

    def mask(raw, pair, deck, pool, groups):
        avg = (raw[0] + raw[1]) / 2
        paid = np.where(groups < 2, (avg + raw[2]) / 2, avg)
        visible = np.stack([raw[0], raw[1], paid])
        price = np.vstack((pair, deck, pool))
        assert np.isfinite(visible).all() and np.isfinite(price).all()
        return (visible < 0.5).all(0) & (price >= 0.6).all(0), visible

    def select(eta, raw, stages, inner, pair, deck, pool, groups, j):
        return mask(raw[:, j], pair, deck, pool, groups[j])[0]

    choices, people, _ = four.history_parts(*args, predict, valid, select)
    train = np.zeros(n, bool)
    train[np.concatenate(people)] = np.concatenate(choices)
    t, q = sv.get_rows("full")
    idx, deck, pool = predict(t, q, True)
    equal(idx, q[valid[q]])
    _, raw, _ = sv.layers("full", ids, y, t, q)
    pair = reg["test"][:, idx]
    loc = idx - n
    test = np.zeros(len(q), bool)
    test[loc], observed = mask(raw[:, loc], pair, deck, pool, cell[idx])
    name, real, _, proxy, locked, ranked, final = live
    with np.load(ev.ROOT / "artifacts/proposal_d14_four_vote/prediction_packet.npz") as z:
        equal(z["ids"], name)
        equal(z["rows"], loc)
        np.testing.assert_allclose(observed, z["checks"][1:], atol=1.0e-10, rtol=0)
        np.testing.assert_allclose(np.vstack([pair, deck, pool]), z["scores"], atol=1.0e-7, rtol=0)
        equal(test[loc], (z["checks"][1:].max(0) < 0.5) & (z["scores"].min(0) >= 0.60))
        equal(test, real & (z["parent"] < 0.5))
    initial = (cell[n:] != 4) & ~proxy & ~ranked & final
    equal(test, initial & locked)
    equal(
        [test.sum(), initial.sum(), (locked & (cell[n:] == 4) & ranked & ~final & proxy).sum()], [10, 68, 0]
    )
    return train, test


def check_rule(args, cell, held, live, early, targets):
    _, y, g, _ = args
    prior, ranked, final, fold, use, _ = held
    choice = use & ~ranked & final & ~prior
    audit = od.evaluate(y, g, cell, (*held[:-1], np.zeros(len(y), bool)), live, audit_only=True)
    counts = np.array(audit["test"])[1::2]
    equal(counts[:, 0], targets[:, 1])
    equal(counts.sum(1), targets[:, 0])
    comparison, ok = compare(g[: len(y)], fold, cell, choice, y, early, targets)
    evidence = audit["results"]["up"]
    train = np.array(comparison["train"])
    equal(train[:, 0] + train[:, 2], np.array(audit["train"])[1::2, 0])
    equal(train[:, 1], np.array(audit["train"])[1::2, 1])
    passed = (
        ok
        and min(*evidence["folds"], evidence["pooled"]["matched"][1], evidence["separated"]["matched"][1]) > 0
    )
    return dict(**comparison, fallback=evidence, passed=passed)


def run():
    args, cell, _ = ev.stage.roster()
    x, y, g, ids = args
    n = len(y)
    context = od.bank(x, g, ids)
    live, _ = od.test(args, cell, context)
    name, real, base, proxy, locked, first, last = live
    target = (cell[n:] != 4) & ~locked & ~first & last & ~proxy
    move = target & ~real
    equal([target.sum(), move.sum(), len(np.unique(g[n:][move]))], [58, 44, 40])
    check = ev.test_reference(args, cell, True)
    equal(check[0], name)
    equal(check[1], real)
    earlier = check[2]
    held, _ = od.history(args, cell, context)
    prior, ranked, final, fold, use, missing = held
    score = json.loads((me.REPORT / "other_missing.json").read_text())
    path = om.OUT / "combined.npz"
    assert me.sha(path) == score["sha256"]
    with np.load(path) as z:
        equal(z["ids"], ids[:n])
        equal(z["ranked"][missing] >= 0.5, z["combined"][missing] >= 0.5)
        equal(z["combined"][use] >= 0.5, final[use])
    repeat = od.evaluate(y, g, cell, (*held[:-1], np.zeros(n, bool)), live, audit_only=True)
    equal(repeat["results"]["up"]["folds"], [24, 3, 8, 18, 14])
    assert repeat["results"] == score["results"] and repeat["test"] == score["test"]
    equal(repeat["train"], score["train"])
    chosen = use & ~ranked & final & ~prior
    equal([chosen.sum(), y[chosen].sum()], [147, 107])
    table = np.array(
        [[int((target & (cell[n:] == c)).sum()), int((move & (cell[n:] == c)).sum())] for c in od.CELLS]
    )
    old = np.array(score["test"])[1::2]
    equal(table[:, 1], old[:, 0])
    equal(table[:, 0], old.sum(1))
    early = reference(args)
    baseline, previous_ok = compare(g[:n], fold, cell, chosen, y, early, table)
    assert previous_ok
    blocked, reserve = protected(args, cell, live)
    count = np.bincount(cell[n:][reserve], minlength=6)[list(od.CELLS)]
    equal(count, [6, 1, 3, 0, 0])
    all_rows = table.copy()
    all_rows[:, 0] += count
    control = check_rule(args, cell, held, (*live[:4], locked & ~reserve, first, last), early, all_rows)
    after = (*held[:4], use & ~blocked, missing)
    comparison = check_rule(args, cell, after, live, early, table)
    omitted = chosen & blocked
    keep = comparison["passed"]
    equal(len(y[chosen & ~blocked]), np.sum(comparison["train"]))
    equal(
        np.array(comparison["fallback"]["folds"])
        + np.bincount(fold[omitted], weights=2 * y[omitted].astype(int) - 1, minlength=5),
        score["results"]["up"]["folds"],
    )
    candidate = base | move
    equal(candidate[locked], real[locked])
    equal([((~candidate) & real).sum(), (candidate & ~real).sum(), (candidate != base).sum()], [75, 44, 44])
    equal(candidate.astype(int) - base, move)
    packet = kv.archive(name, candidate, keep, output=OUT / "matched_both.csv")
    report = dict(
        protocol=PROTOCOL,
        seed=rs.SEED,
        draws=rs.DRAWS,
        cells=od.CELLS,
        train_columns=["fixed_both", "all_harmed", "fixed_main_only"],
        test_columns=["eligible_proxy", "matched"],
        upgrade_by_order=len(np.unique(g[n:][move])),
        earlier_support=int((move & ~earlier).sum()),
        correction="cbfbc36d",
        before=dict(point=baseline["main"]["point"], folds=score["results"]["up"]["folds"]),
        visible_gate=dict(
            train=int(blocked.sum()),
            omitted=int(omitted.sum()),
            fixed=int(y[omitted].sum()),
            test=count.tolist(),
        ),
        all_exclusions=control,
        depends_on_gate=keep and not control["passed"],
        **comparison,
        packet=packet,
        advance=packet["saved"],
        preferred=119 if packet["saved"] else 75,
        limits="The symmetric visible gate reproduces the 10 prior test upgrades. It does not recover every historical training vote. Only 44 upward changes are assessed here. No test outcomes. The matched-mix calculation assumes transfer of stratum rates. Earlier and main references use the same legacy vote surrogate and the same development data.",
    )
    (me.REPORT / "matched_both.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["visible_gate"], report["preferred"], control["passed"], comparison["passed"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
