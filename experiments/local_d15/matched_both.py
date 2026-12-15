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
    comparison, keep = compare(g[:n], fold, cell, chosen, y, reference(args), table)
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
        fallback=score["results"]["up"],
        **comparison,
        packet=packet,
        advance=packet["saved"],
        limits="Only 44 upward changes are assessed here. No test outcomes. The matched-mix calculation assumes transfer of stratum rates. Earlier and main references use the same legacy vote surrogate and the same development data.",
    )
    (me.REPORT / "matched_both.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(comparison, report["earlier_support"], packet, flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
