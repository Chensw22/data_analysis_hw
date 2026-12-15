"""Replay the fare vote before the continuous model and protect both earlier corrections."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.local_d15 import fare_restore as restore, party_risk as risk, confident_party as cp
from experiments.local_d15.party_increment import ev, me, kv, rs, equal
from export_fare_deck_n26 import combine

PROTOCOL = restore.PROTOCOL
ARMS = ("fare", "original")


def unconditional(eta, vote, stages, inner):
    # Whether the downstream rule overrides the incoming vote for this row.
    def decide(value):
        prior = np.full(len(vote), value)
        return ev.et.decisions(np.zeros(len(vote), int), stages, inner, prior)[0] >= 0.5

    return decide(0.25) == decide(0.75)


def substitute(mitra, prior, raw, fine, eligible):
    new = combine(mitra, raw, fine, eligible) >= 0.5
    new[~eligible] = prior[~eligible]
    equal(prior[eligible], mitra[eligible] >= 0.5)
    equal(new, np.where(eligible & ((raw >= 0.5) == prior), fine >= 0.5, prior))
    return new


def build(source=None):
    args, cell, live, panels, flags, sources = risk.inc.inputs() if source is None else source
    x, y, g, ids = args
    n = len(y)
    name, real, base, vote, locked, _, final = live
    prev, _, missing, blocked, reserve, _ = flags
    active = x.TotalPaid.gt(0).fillna(False).to_numpy(bool)
    assert not active[cell >= 4].any()
    check = json.loads(restore.REPORT.read_text())
    assert check["protocol"] == PROTOCOL
    assert restore.record()["model_sha256"] == check["test_sha"]
    yes, _, _, _, late, _, _ = ev.held(args, cell, False, decide=unconditional)
    force = np.zeros(n, bool)
    force[yes] = late
    revised = prev.copy()
    context = {}
    for k, t, q, new in me.plans(ids[:n]):
        assert not np.intersect1d(g[t], g[q]).size
        scores, record = restore.cached(k, ids, t, q, y[t])
        for a in record:
            equal(record[a], check["folds"][k][a])
        m = me.mf.forecasts(k, ids, t, q, y[t])
        with np.load(ev.OUT / f"stage{k}.npz") as z:
            equal(z["t"], t)
            equal(z["u"][: len(q)], q)
            inputs = (z["eta"], z["stages"][:, : len(q)], z["inner"][:, :, : len(q)])
            bills = z["scores"][: len(q)], z["values"][: len(q)]
        eta, stages, inner = inputs
        old = ev.rv.ballots(cell[q] == 4, m, m, m, *bills)[kv.MAIN]
        equal(prev[q], ev.decision(eta, old, stages, inner))
        next_vote = substitute(m, old, *scores, active[q])
        revised[q] = ev.decision(eta, next_vote, stages, inner)
        late = unconditional(eta, old, stages, inner)
        equal(late[cell[q] == 4], force[q][cell[q] == 4])
        force[q] = late
        context[k] = (t, q, m, next_vote, inputs, bills)
    equal(prev[~active[:n]], revised[~active[:n]])
    # Inputs reconstructed by ev.test_reference are checked against the archived full fit.
    mitra = pd.read_csv(
        ev.ROOT / "artifacts/proposal_online_first_counts15/test_probabilities.csv",
        converters={"probability": float},
    )
    equal(mitra.PassengerId, name)
    with np.load(restore.FILE) as z:
        equal(z["passenger"], name)
        equal(z["eligible"], active[n:])
        predicted = z["raw"], z["fine"]

    def replay(eta, v, stages, inner):
        equal(ev.decision(eta, v, stages, inner), vote)
        m = mitra.probability.to_numpy()
        now = substitute(m, v, *predicted, active[n:])
        bills = (
            ev.rv.archive(ev.rv.zero.NAME, name)[1]["scores"],
            ev.rv.archive(ev.rv.joint.NAME, name)[1]["values"],
        )
        context[-1] = (np.arange(n), np.arange(n, len(ids)), m, now, (eta, stages, inner), bills)
        return np.stack([ev.decision(eta, now, stages, inner), unconditional(eta, v, stages, inner)])

    response = ev.test_reference(args, cell, False, decide=replay)[2]
    new, always = response
    equal(vote[~active[n:]], new[~active[n:]])
    assert not (locked & ~reserve & ~always).any()
    equal([force.sum(), always.sum()], [61, 41])
    guards = blocked | force, reserve | always
    return (args, cell, live, panels, missing, guards, sources), context, [(revised, new), (prev, vote)]


def assess(data, train, proxy):
    args, cell, live, panels, missing, guards, _ = data
    _, y, g, _ = args
    n = len(y)
    name, real, base, _, locked, _, last = live
    blocked, reserve = guards
    party = np.bincount(g)[g] > 1
    check = (cell[n:] != 4) & ~locked
    diff = (real != proxy) & check
    proposed, match, targets, summary = risk.inc.roster(args, cell, live, reserve, proxy)
    assert not (proposed & locked).any()
    selected = g[n:][match]
    bins = (cell[n:] * 2 + last)[match]
    candidate = np.where(match, last, base)
    equal(candidate[locked], real[locked])
    equal(candidate[base != real], base[base != real])
    summary.update(
        disagreements=int(diff.sum()),
        multi_disagreements=int((diff & party[n:]).sum()),
        compared=int(check.sum()),
        total=int((candidate != real).sum()),
    )
    print(summary, flush=True)
    result = {}
    passed = bool(match.any())
    rng = np.random.default_rng(risk.SEED)
    for key, (fold, first, final) in panels.items():
        chosen = risk.inc.scope(party[:n], cell[:n], first, final, train, blocked) & ~missing
        cost = missing & (final != y)
        rows = np.flatnonzero(chosen | cost)
        flags = np.zeros((n, 24), int)
        flags[rows, 2 * (2 * cell[rows] + final[rows]) + (final[rows] != y[rows])] = 1
        metrics = cp.evaluate(flags, g[:n], selected, targets, bins, rng)
        delta = (chosen & (final == y)).astype(int) - (chosen & (final != y)) - cost
        by_fold = np.bincount(fold, weights=delta).astype(int)
        result[key] = dict(
            fixed=int((chosen & (final == y)).sum()),
            harmed=int((chosen & (final != y)).sum()),
            charged=int(cost.sum()),
            nets=by_fold.tolist(),
            **metrics,
        )
        if key != "3":
            passed &= (
                min(metric[s]["interval"][0] for metric in metrics.values() for s in ("booking", "block")) > 0
            )
        print(
            key,
            by_fold,
            [(a, v["fixed"]["mean"], v["booking"]["interval"]) for a, v in metrics.items()],
            flush=True,
        )
    return dict(roster=summary, results=result, passed=bool(passed)), candidate


def run():
    data, _, options = build()
    (x, y, g, ids), cell, live, panels, missing, (blocked, reserve), sources = data
    results = {}
    choices = []
    for key, args in zip(ARMS, options, strict=True):
        results[key], candidate = assess(data, *args)
        choices.append(candidate)
    old, new = choices[1], choices[0]
    parent = json.loads((me.REPORT / "party_increment.json").read_text())["packet"]
    equal(pd.read_csv(ev.ROOT / parent["file"]).Transported, old)
    a, b = [results[name]["roster"]["disagreements"] for name in ARMS]
    equal([a, b], [69, 94])
    accepted = results["fare"]["passed"] and a < b
    archive = kv.archive(live[0], new, accepted, output=restore.OUT / "fare_party.csv")
    report = dict(
        protocol=PROTOCOL,
        sources=sources,
        protected=[int(blocked.sum()), int(reserve.sum())],
        seed=risk.SEED,
        repeats=risk.REPEATS,
        draws=rs.DRAWS,
        variants=results,
        added=int(((new != live[2]) & (old == live[2])).sum()),
        removed=int(((old != live[2]) & (new == live[2])).sum()),
        packet=archive,
        advance=archive["saved"],
        limits="The additional historical step improves agreement on unlabeled predictions only. This is not an evaluation against hidden outcomes.",
    )
    (me.REPORT / "fare_ballot.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
