"""Paired evaluation of the unchanged nomination rule with all Earth nonpayers covered."""

import argparse
import json
import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import extended_stage as stage, matched_down as md
from experiments.local_d15.extended_stage import PROTOCOL, COMP, OUT, et, fr, me, rv, sv, equal
from experiments.local_d15 import keep_vote as kv

ROOT = me.mf.ROOT


def added_eta(k, ids, ask, first, *, directory=COMP):
    terms = {}
    for name in ("caus", "tab", "conf"):
        with np.load(directory / f"{name}{k}.npz") as z:
            equal(z["ask"], ask)
            equal(z["ids"], ids[ask])
            for col in ("ordinary", "eight", "tab", "repr_p", "sensitive", "real", "control"):
                if col in z:
                    terms[col] = z[col]
    x = {k: sv.odds(v) for k, v in terms.items()}
    eta = (
        sv.odds(first)
        + 0.5 * (x["eight"] - x["ordinary"])
        + 0.5 * (x["repr_p"] - x["tab"])
        + 0.25 * (x["sensitive"] - x["repr_p"])
        + 0.25 * (x["real"] - x["control"]).mean(0)
    )

    def ratio(p):
        p = np.clip(p, 1.0e-7, 1.0 - 1.0e-7)
        return p / (1.0 - p)

    r = {k: ratio(v) for k, v in terms.items()}
    check = (
        ratio(first)
        * np.sqrt(r["eight"] / r["ordinary"])
        * (r["repr_p"] * r["sensitive"] / r["tab"] ** 2) ** 0.25
    )
    check *= np.prod(r["real"] / r["control"], axis=0) ** 0.125
    np.testing.assert_allclose(eta, np.log(check), atol=1e-11, rtol=0)
    return eta


def decision(eta, vote, stages, inner):
    p = sv.reference(eta, vote)
    raw = et.decisions(np.zeros(len(vote), int), stages, inner, p)[0] >= 0.5
    other = kv.independent(eta, p, stages, inner, vote)[0]
    equal(raw, other)
    return raw


def held(args, cell, early, *, decide=decision):
    x, y, g, ids = args
    extra = list(me.plans(ids[: len(y)]))
    records = json.loads((me.REPORT / "extended_stage.json").read_text())["folds"]
    models = json.loads((me.REPORT / "mitra_extend.json").read_text())["folds"]
    rows = []
    for k, t, q, new in extra:
        path = OUT / f"stage{k}.npz"
        assert me.sha(path) == records[k]["sha256"]
        with np.load(path) as z:
            u = z["u"]
            n = len(q)
            ask = u[n:]
            equal(z["t"], t)
            equal(u[:n], q)
            equal(z["ids"], ids[u])
            equal(np.sort(ask), np.sort(new[cell[new] == 4]))
            assert not np.intersect1d(g[t], g[u]).size
            p, info = me.extended(k, ids, y, t, q, new)
            assert info == models[k]
            m = p[pd.Index(np.r_[q, new]).get_indexer(u)]
            active = cell[u] == 4
            vote = rv.ballots(active, m, m, m, z["scores"], z["values"])[kv.MAIN]
            if early:
                eta = logit(z["first"])
            elif len(ask):
                eta = np.r_[z["eta"], added_eta(k, ids, ask, z["first"][n:])]
            else:
                eta = z["eta"]
            stages, inner = z["stages"], z["inner"]
            enlarged = decide(eta, vote, stages, inner)
            prior = enlarged.copy()
            prior[:n] = decide(eta[:n], vote[:n], stages[:, :n], inner[:, :, :n])
            final = logit(stages[-1]) + z["shift"]
            down = (z["ranked"] >= 0.5) & (final < 0)
            equal(down, (z["ranked"] >= 0.5) & (stages[-1] / (1 - stages[-1]) * np.exp(z["shift"]) < 1))
            rows.append(
                (
                    u[active],
                    np.full(active.sum(), k),
                    (np.arange(len(u)) >= n)[active],
                    down[active],
                    prior[active],
                    enlarged[active],
                    final[active] >= 0,
                )
            )
    joined = tuple(np.concatenate(v) for v in zip(*rows, strict=True))
    equal(np.sort(joined[0]), np.flatnonzero(cell[: len(y)] == 4))
    return joined


def test_reference(args, cell, early, *, decide=decision):
    x, y, g, ids = args
    t, q = sv.get_rows("full")
    equal(t, np.arange(len(y)))
    equal(q, np.arange(len(y), len(ids)))
    order = ids[q]
    a = cell[q] == 4
    scores, values = rv.refit(rv.designs(ids), y, t, q)
    rv.verify(order, scores, values)
    eta, base, tab = sv.layers("full", ids, y, t, q)
    if early:
        eta = logit(sv.global_scores("full", t, q, ids)[0])
        truth_vote = sv.binary_vote.official_vote(order)
        frame = pd.read_csv(ROOT / "artifacts/proposal_rank_first_causilo_incumbent/submission.csv")
        equal(frame.PassengerId, order)
        equal(sv.reference(eta, truth_vote) >= 0.5, frame.Transported)
    m = pd.read_csv(
        ROOT / "artifacts/proposal_online_first_counts15/test_probabilities.csv",
        converters={"probability": float},
    )
    equal(m.PassengerId, order)
    equal(m.probability >= 0.5, rv.ma.original(order))
    vote = rv.ballots(a, m.probability.to_numpy(), tab, base[0], scores, values)[kv.MAIN]
    inner = et.refits(None, "test", x, y, g, ids, np.zeros(len(q), int), base)
    names, score = fr.four_choice.scored()
    equal(names, order)
    actual = score >= 0.5
    protected = actual != (kv.late_transfer.official(order) >= 0.5)
    equal(protected.sum(), 34)
    assert me.sha(fr.CACHE) == json.loads((me.REPORT / "full_roster.json").read_text())["sha256"]
    with np.load(fr.CACHE) as z:
        equal(z["ids"], order)
        proxy = decide(eta, vote, np.stack([z[k] for k in et.STAGES]), inner)
        return order, actual, proxy, protected, a, z["ranked"] >= 0.5, z["combined"] >= 0.5


def full(args, cell, early):
    order, actual, proxy, protected, a, ranked, final = test_reference(args, cell, early)
    down = a & ranked & ~final & ~protected
    flags = [down & proxy & actual, down & proxy & ~actual, down & ~proxy & actual, down & ~proxy & ~actual]
    equal(np.sum(flags, axis=0), down)
    return order, actual, flags, int(((proxy != actual) & a).sum())


def run(early):
    args, cell, missing = stage.roster()
    x, y, g, ids = args
    n = len(y)
    age = x.Age.to_numpy(float)
    idx, fold, added, down, prior, wide, final = held(args, cell, early)
    equal(np.sort(idx[added]), np.flatnonzero(missing))
    equal([added.sum(), down[added].sum(), y[idx[added & down]].sum()], [140, 38, 10])
    order, real, flags, diff = full(args, cell, early)
    selected = prior & down
    truth = y[idx] == 1
    fixed = selected & ~truth
    harmed = selected & truth
    old = ~added
    lower = np.zeros(n, bool)
    lower[idx] = down
    choice = np.zeros(n, bool)
    choice[idx] = selected
    target = y == 1
    columns = [
        choice & ~target,
        choice & target,
        lower & ~choice,
        lower & ~choice & target,
        np.zeros(n, bool),
        np.zeros(n, bool),
    ]
    rng = np.random.default_rng(md.SEED)
    a = md.totals(g[:n], age[:n], columns, rng)
    b = md.totals(g[n:], age[n:], flags, rng)
    pooled = md.stress(a.sum(1, keepdims=True), b.sum(1, keepdims=True))
    strat = md.stress(a, b)

    def detail(i, pred):
        mark = i & down & pred
        delta = mark.astype(int) * np.where(truth, -1, 1)
        counts = np.bincount(fold, weights=delta, minlength=5).astype(int)
        equal(counts.sum(), delta.sum())
        return dict(
            n=int(i.sum()),
            scope=int((i & down).sum()),
            before=int(((pred == truth) & i).sum()),
            combined=int(((final == truth) & i).sum()),
            after=int((((pred & ~mark) == truth) & i).sum()),
            fixed=int((delta > 0).sum()),
            harmed=int((delta < 0).sum()),
            net=int(delta.sum()),
            fold=counts.tolist(),
        )

    all_rows = np.ones_like(old)
    stats = dict(
        old=detail(old, prior),
        added=detail(added, prior),
        total=detail(all_rows, prior),
        rerank=detail(all_rows, wide),
    )
    equal(stats["total"]["net"], fixed.sum() - harmed.sum())
    equal(stats["total"]["net"], stats["total"]["after"] - stats["total"]["before"])
    passed = min(stats["total"]["fold"]) >= 0 and min(pooled["matched"][1], strat["matched"][1]) > 0
    packet = None
    if not early:
        prev = json.loads((me.REPORT / "historical_gap.json").read_text())
        equal([fixed[old].sum(), harmed[old].sum()], [105, 53])
        equal(stats["old"]["fold"], prev["historical_by_fold"])
        equal(b[0], prev["test"])
        equal(diff, 44)
        candidate = real & ~flags[0]
        assert len(order) == 4277 and flags[0].sum() == 75
        packet = kv.archive(order, candidate, False)
        equal(packet["sha256"], prev["packet"]["sha256"])
        if passed and packet["minimum_difference"] > 0:
            packet = kv.archive(order, candidate, True, output=OUT / "matched_down.csv")
    report = dict(
        protocol=PROTOCOL,
        reference="59254610" if early else "59376537",
        seed=md.SEED,
        draws=md.DRAWS,
        test_differences=diff,
        train_columns=md.TRAIN,
        test_columns=md.TEST,
        train=a[0].tolist(),
        test=b[0].tolist(),
        changes_to_old_ranks=int((prior != wide).sum()),
        details=stats,
        pooled=pooled,
        stratified=strat,
        packet=packet,
        advance=bool(packet and packet["saved"]),
        limits="These are simulated references using old predictions trained on the same orders only. Development data have been used repeatedly. Estimated net lower bounds assume test-to-development transfer of the reference mismatch rates. No leaderboard response or test outcome is used for training.",
    )
    print(stats, flush=True)
    print(diff, b[0].sum(0), pooled["matched"], strat["matched"], packet, flush=True)
    name = "early" if early else "full"
    (me.REPORT / f"extended_{name}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--early", action="store_true")
    with threadpool_limits(1):
        run(parser.parse_args().early)
