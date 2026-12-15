"""Separate uncertainty in the rates from variation of outcomes for an unchanged roster."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import extended_vote as ev, roster_shift as rs

PROTOCOL = "9882aa57"
SEED = 20270222
REPS = 20
equal = ev.equal


def strict(eta, vote, stages, inner):
    root = ev.sv.reference(eta, vote)
    original = ev.decision(eta, vote, stages, inner)

    def constant(p):
        return ev.et.decisions(np.zeros(len(vote), int), stages, inner, np.full(len(vote), p))[0] >= 0.5

    low, high = constant(0.01), constant(0.99)
    equal(original, np.where(root >= 0.5, high, low))
    assert not (low & ~high).any()
    return original & (root >= 0.5) & vote & (high != low)


def forecast(counts, groups, unit, targets):
    rng = np.random.default_rng(SEED)
    _, inv = np.unique(unit, return_inverse=True)
    h = counts.sum(-1)
    rate = counts[..., 0] / np.maximum(1, h)
    m, c = targets.T
    equal(np.bincount(groups, minlength=12), m)
    net = []
    for _ in range(REPS):
        u = rng.random((len(h), int(inv.max() + 1)))
        correct = u[:, inv] < rate[:, groups]
        amount = np.column_stack([correct[:, groups == j].sum(1) for j in range(12)])
        kept = np.maximum(0, amount - (m - c))
        equal(kept, c - np.minimum(c, m - amount))
        net.append(2 * kept.sum(1) - c.sum())
    out = np.concatenate(net)
    assert np.all((out % 2 == 1) & (abs(out) <= 75))
    return dict(
        units=len(np.unique(unit)),
        draws=len(out),
        mean=round(float(out.mean()), 4),
        interval=np.quantile(out, [0.025, 0.5, 0.975], method="inverted_cdf").tolist(),
        nonpositive=float((out <= 0).mean()),
    )


def verify(args, cell):
    _, y, g, _ = args
    n = len(y)
    i, f, _, down, ref, _, _ = ev.held(args, cell, False)
    j, z, _, condition, aligned, _, _ = ev.held(args, cell, False, decide=strict)
    for a, b in ((i, j), (f, z), (condition, down)):
        equal(a, b)
    name, real, proxy, keep, earth, first, last = ev.test_reference(args, cell, False)
    alt = ev.test_reference(args, cell, False, decide=strict)
    for a, b in zip((name, real, keep, earth, first, last), (*alt[:2], *alt[3:]), strict=True):
        equal(a, b)
    scope = earth & first & ~last
    proposed = scope & proxy
    equal(proposed, scope & alt[2])
    equal([keep.sum(), (keep & scope).sum(), (keep & proposed).sum()], [34, 7, 0])
    summary = json.loads((ev.me.REPORT / "extended_full.json").read_text())
    packet = summary["packet"]
    path = ev.ROOT / packet["file"]
    assert ev.me.sha(path) == packet["sha256"]
    frame = pd.read_csv(path)
    equal(frame.PassengerId, name)
    equal(frame.Transported, real & ~proposed)
    q = np.flatnonzero(proposed)
    equal(
        [len(q), real[q].sum(), len(np.unique(g[n:][q])), len(np.unique(g[n:][q[real[q]]]))], [82, 75, 74, 67]
    )
    chosen = down & ref
    second = down & aligned
    equal(second, second & chosen)
    equal([chosen.sum(), y[i[chosen]].sum(), second.sum(), y[i[second]].sum()], [186, 61, 184, 61])
    return i, f, (chosen, second), q, real[q], packet["sha256"]


def run():
    args, cell, _ = ev.stage.roster()
    x, y, g, ids = args
    n = len(y)
    i, f, moves, q, matched, digest = verify(args, cell)
    age = x.Age.to_numpy(float)
    groups = (
        4 * ((age >= 25).astype(int) + (age >= 45).astype(int))
        + 2 * x.CryoSleep.eq("True").fillna(False).to_numpy(int)
        + (np.bincount(g)[g] == 1)
    )
    strata = groups[n:][q]
    targets = np.column_stack([np.bincount(a, minlength=12) for a in (strata, strata[matched])])
    lookup = groups[i] * 2 + y[i].astype(int)
    mat = np.zeros((n, 2, 24), int)
    for j, select in enumerate(moves):
        mat[i[select], j, lookup[select]] = 1
    byfold = np.zeros((5, 2, 24), int)
    np.add.at(byfold, f, mat[i])
    total = mat.sum(0)
    equal(total, byfold.sum(0))
    prev = json.loads((ev.me.REPORT / "roster_shift.json").read_text())
    assert prev["sha256"] == digest
    blocks = (g - 1) // 128
    rng = np.random.default_rng(rs.SEED)
    orig = np.vstack(
        [total[0], (total - byfold)[:, 0], *[rs.samples(mat[:, 0], key[:n], rng) for key in (g, blocks)]]
    ).reshape(-1, 12, 2)
    assert rs.evaluate(orig, np.arange(12), targets) == prev["results"]["joint"]
    rng = np.random.default_rng(rs.SEED)
    samples = np.vstack(
        [
            total[None],
            total - byfold,
            *[rs.samples(mat.reshape(n, -1), key[:n], rng).reshape(-1, 2, 24) for key in (g, blocks)],
        ]
    )
    equal(samples[:6, 0], orig[:6].reshape(6, -1))
    units = dict(person=q, booking=g[n:][q], block=blocks[n:][q])
    result = {}
    for j, label in enumerate(("original", "both_sides")):
        data = samples[:, j].reshape(-1, 12, 2)
        by = byfold[:, j].reshape(5, 12, 2).sum(1)
        stats = rs.evaluate(data, np.arange(12), targets)
        scenario = {}
        for kind, values in zip(("booking", "block"), np.split(data[6:], 2), strict=True):
            scenario[kind] = {a: forecast(values, strata, b, targets) for a, b in units.items()}
        result[label] = dict(
            orders=len(np.unique(g[i[moves[j]]])),
            fold_fixed_harmed=by.tolist(),
            rates=stats,
            scenarios=scenario,
        )
        print(
            label,
            stats["point"],
            stats["booking"],
            stats["block"],
            by.tolist(),
            scenario["booking"]["booking"],
            flush=True,
        )
    s = result["both_sides"]["rates"]
    holds = s["unsupported"] == 0 and min(s["booking"][0], s["block"][0], *s["leave_one_fold_out"]) > 0
    report = dict(
        protocol=PROTOCOL,
        sha256=digest,
        development_seed=rs.SEED,
        draws=rs.DRAWS,
        outcome_seed=SEED,
        repeats=REPS,
        sizes=[len(t) for _, t, _, _ in ev.me.plans(ids[:n])],
        roster=dict(proxy=82, selected=75, orders=67, protected=34, excluded_by_protection=0),
        results=result,
        retained=holds,
        interval_order=[0.025, 0.5, 0.975],
        limits="Conditions on development rates transferring to these 12 groups. The three dependence assumptions are scenarios only. No refitting or selection uncertainty. No observed test outcomes.",
    )
    (ev.me.REPORT / "outcome_risk.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
