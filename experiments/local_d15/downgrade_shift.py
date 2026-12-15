"""Stress the fixed shortlist under matched training size and tree disagreement counts."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import roster_shift as shift, native_support as ns

cv, fs, ai, ev = ns.cv, ns.fs, ns.ai, ns.vote
PROTOCOL = "a45995b2"
SEED = 20270331


def counts(scores):
    return (scores >= 0.5).sum(0)


def frequencies(v):
    return np.bincount(v, minlength=5)


def prepare(args, cell, sources):
    x, y, g, ids = args
    n = len(y)
    j, f, _, down, proxy, _, _ = ev.held(args, cell, False)
    names, actual, flags, _ = ev.full(args, cell, False)
    cv.equal(ids[n:], names)
    cv.equal(flags[0], ns.checked("extended_full", 75, names, actual))
    current = ns.checked("location_veto", 74, names, actual)
    assert not np.any(current & ~flags[0])
    active = down & proxy
    chosen = j[active]
    cv.equal([len(chosen), y[chosen].sum(), flags[1].sum()], [186, 61, 7])
    p = ai.priors(args, cell, sources)[0]
    X, col = ns.aa.design(x, g)
    cols = ns.nc.inputs(x, g, ids)[1][2].iloc[:, 15:]
    old = fs.rb.report("native_support")
    assert old["features"] == cols.columns.tolist() and old["protocol"] == ns.PROTOCOL
    design = np.column_stack([X, cols]), col, p
    proposed = flags[0] | flags[1]
    test = np.flatnonzero(proposed) + n
    cv.equal(len(test), 82)
    supported = current[proposed]
    original = flags[0][proposed]
    vote = np.full(len(chosen), -1)
    reduced = []
    for k, t, q, other in ev.me.plans(ids[:n]):
        mask = f[active] == k
        check = chosen[mask]
        assert np.isin(check, np.r_[q, other]).all()
        s = counts(ns.predict(design, g, cell, t, np.r_[check, test], y))
        vote[mask] = s[: len(check)]
        reduced.append(s[len(check) :])
    full = counts(ns.predict(design, g, cell, np.arange(n), test, y))
    cv.equal(frequencies(vote), old["votes"]["train"])
    cv.equal(frequencies(vote[y[chosen] == 1]), old["votes"]["train_positive"])
    cv.equal(frequencies(full[supported]), old["votes"]["test"])
    return chosen, f[active], vote, original, supported, np.stack(reduced), full


def targets(votes, selected, drop):
    # Rows are dependent re-evaluations of the same passengers.
    keep = ~drop
    assert not (selected & drop).any()
    table = np.eye(5)[votes].mean(0)
    counts = np.column_stack((table[keep].sum(0), table[selected].sum(0)))
    np.testing.assert_allclose(counts.sum(0), [selected.sum() + 7, selected.sum()], rtol=0, atol=1e-12)
    return counts


def evaluate(data, target, pooled=False):
    x = shift.evaluate(data, np.arange(5) * int(not pooled), target)
    if not pooled:
        total = shift.lower(data, target[:, 0], target[:, 1])
        direct = np.array([m * (a - b) / (a + b) - (m - c) if a + b else -c for a, b, m, c in x["cells"]])
        direct = np.maximum(direct, -target[:, 1])
        np.testing.assert_allclose(total[0], direct, atol=1e-10, rtol=0)
        x["four_against"] = dict(
            point=round(float(total[0, 4]), 4),
            booking=np.quantile(total[6 : 6 + shift.DRAWS, 4], [0.025, 0.975]).round(4).tolist(),
            block=np.quantile(total[6 + shift.DRAWS :, 4], [0.025, 0.975]).round(4).tolist(),
        )
    return x


def run():
    args, cell, _ = ev.stage.roster()
    x, y, g, ids = args
    n = len(y)
    sources = {}
    chosen, fold, vote, old, now, reduced, full = prepare(args, cell, sources)
    mat = np.zeros((n, 10), int)
    mat[chosen, 2 * vote + y[chosen].astype(int)] = 1
    totals = mat.sum(0)
    subs = np.stack([mat[chosen[fold == k]].sum(0) for k in range(5)])
    cv.equal(subs.sum(0), totals)
    rng = np.random.default_rng(SEED)
    samples = np.vstack(
        [totals, totals - subs, shift.samples(mat, g[:n], rng), shift.samples(mat, (g[:n] - 1) // 128, rng)]
    ).reshape(-1, 5, 2)
    results = {}
    counts_by_model = np.stack([frequencies(r[now]) for r in reduced])
    for version, mask in (("current", now), ("previous", old)):
        drop = old & ~mask
        matched = targets(reduced, mask, drop)
        trained = targets(full[None, :], mask, drop)
        if version == "current":
            np.testing.assert_allclose(matched[:, 1], counts_by_model.mean(0), rtol=0, atol=1e-12)
        results[version] = dict(
            matched=evaluate(samples, matched),
            full=evaluate(samples, trained),
            pooled=evaluate(samples, matched, True),
        )
    row = results["current"]["matched"]
    support = (
        not row["unsupported"]
        and min(row["booking"][0], row["block"][0], row["without_largest"], *row["leave_one_fold_out"]) > 0
    )
    cv.equal(results["previous"]["pooled"]["point"], fs.rb.report("roster_shift")["results"]["all"]["point"])
    report = dict(
        protocol=PROTOCOL,
        sources=sources,
        seed=SEED,
        draws=shift.DRAWS,
        training=frequencies(vote).tolist(),
        current_full=frequencies(full[now]).tolist(),
        current_reduced=counts_by_model.tolist(),
        results=results,
        conditional_support=bool(support),
        limits="Assumes historical correction rates transfer within each opposition count. Fixed test roster and proxy errors. Conditional intervals do not predict actual leaderboard movement.",
    )
    print(row, counts_by_model, support, flush=True)
    (cv.REPORT / "downgrade_shift.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
