"""Trace prediction discrepancies through the hard vote chain without any leaderboard inference."""

import json
import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import keep_vote as kv
from experiments.local_d15.keep_vote import rv, fr, et, sv, equal, ROOT

PROTOCOL = "bcdc46b2"
START = "proposal_n24_selected_dissent"
LAST = "proposal_d01_replicated_missing_receipts"


def trace(ids):
    name = LAST
    source = {}
    digests = {}
    expected = None
    while True:
        path = ROOT / "artifacts" / name / "submission.csv"
        record = json.loads((ROOT / "reports" / name / "manifest.json").read_text())
        sha = fr.cv.b.sha256(path)
        assert sha == record["sha256"] and (expected is None or sha == expected)
        table = pd.read_csv(path)
        equal(table.PassengerId, ids)
        assert name not in source and table.Transported.dtype == bool
        source[name] = table.Transported.to_numpy()
        digests[name] = sha
        if name == START:
            break
        name, expected = next(iter(record["parents"].items()))
    return dict(reversed(source.items())), digests


def bridge(source, ids, active):
    p = pd.read_csv(
        ROOT / "artifacts/proposal_online_first_counts15/test_probabilities.csv",
        converters={"probability": float},
    )
    equal(p.PassengerId, ids)
    prob = p.probability.to_numpy()
    equal(prob >= 0.5, rv.ma.original(ids))
    first, z = rv.archive(rv.zero.NAME, ids)
    second, u = rv.archive(rv.joint.NAME, ids)
    before = "proposal_n28_profile_and_bill_review"
    equal(source[before], z["parent"] >= 0.5)
    equal(first, source[rv.zero.NAME])
    equal(second, source[rv.joint.NAME])
    equal(first, u["parent"] >= 0.5)
    confidence = abs(logit(prob.clip(0.003, 0.997)))

    def finish(v):
        return v ^ (active & rv.joint.policies(u["values"], v, confidence)[rv.joint.RULE])

    def both(v):
        margin = np.where(v, confidence, -confidence)
        flip = rv.zero.apply(z["scores"], margin, v, active, np.ones_like(active))
        return finish(v ^ flip)

    proxy = both(prob >= 0.5)
    equal(proxy, rv.ballots(active, prob, prob, prob, z["scores"], u["values"])[kv.MAIN])
    remaining = list(source)[list(source).index(rv.joint.NAME) :]
    return dict(
        proxy=proxy, upstream=both(source[before]), first=finish(first), **{k: source[k] for k in remaining}
    )


def inputs():
    x, y, g, ids = fr.cv.b.load_manifest()
    t, q = sv.get_rows("full")
    equal(t, np.arange(len(y)))
    equal(q, np.arange(len(y), len(ids)))
    assert not np.intersect1d(g[t], g[q]).size
    order = ids[q]
    active = fr.cv.at.profiles(x, g)[0][q] == 4
    raw, digests = trace(order)
    equal(raw[LAST], sv.binary_vote.official_vote(order))
    votes = bridge(raw, order, active)
    eta, base, _ = sv.layers("full", ids, y, t, q)
    inner = et.refits(None, "test", x, y, g, ids, np.zeros(len(q), int), base)
    names, p = fr.four_choice.scored()
    equal(names, order)
    real = p >= 0.5
    protected = real != (kv.late_transfer.official(order) >= 0.5)
    equal(protected.sum(), 34)
    assert fr.cv.b.sha256(fr.CACHE) == json.loads((fr.cv.REPORT / "full_roster.json").read_text())["sha256"]
    with np.load(fr.CACHE) as z:
        equal(z["ids"], order)
        stages = np.stack([z[k] for k in et.STAGES])
        candidate = active & (z["ranked"] >= 0.5) & (z["combined"] < 0.5) & ~protected
        endpoints, _ = kv.changes(
            eta, stages, inner, z["shift"], active, [np.zeros_like(real), np.ones_like(real)]
        )
        assert not (endpoints[0] & ~endpoints[1]).any()
        for v in [*raw.values(), *votes.values()]:
            direct = kv.independent(eta, z["combined"], stages, inner, v)[0]
            equal(direct, np.where(v, endpoints[1], endpoints[0]))
    return active, raw, digests, votes, real, candidate, endpoints


def audit(chain, active, real, candidate, ends):
    results = {}
    residual = []
    previous = None
    for key, vote in chain.items():
        old = np.where(vote, ends[1], ends[0])
        extra = old & ~real & candidate
        missing = ~old & real & candidate
        both = candidate & old & real
        row = dict(
            different_vote=int((active & (vote != chain[LAST])).sum()),
            different_replay=int((active & (old != real)).sum()),
            intersection=int(both.sum()),
            extra=int(extra.sum()),
            missing=int(missing.sum()),
        )
        if previous is not None:
            changed = (previous != old) & candidate
            row.update(
                to_reference=int((changed & (old == real)).sum()), away=int((changed & (old != real)).sum())
            )
        results[key] = row
        previous = old
        residual.append(np.stack([extra, missing]))
    flags = np.stack(residual)
    stable = flags[-1]
    for j, key in reversed(list(enumerate(chain.items()))[1:]):
        label = key[0]
        final_fix = flags[0] & flags[j - 1] & ~stable
        results[label]["last_resolution"] = final_fix.sum(1).tolist()
        stable = stable | flags[j - 1]
    remain = flags[0] & flags[-1]
    resolved = np.sum([v["last_resolution"] for v in list(results.values())[1:]], axis=0)
    equal(resolved + remain.sum(1), flags[0].sum(1))
    return results, remain.sum(1).tolist()


def run():
    active, raw, digests, votes, real, candidate, ends = inputs()
    equal(active.sum(), 861)
    chain, remain = audit(votes, active, real, candidate, ends)
    history, _ = audit(raw, active, real, candidate, ends)
    equal([chain["proxy"][k] for k in ("intersection", "extra", "missing")], [75, 7, 8])
    assert history[LAST]["different_replay"] == chain[LAST]["different_replay"]
    report = dict(
        protocol=PROTOCOL,
        source_hashes=digests,
        n=int(active.sum()),
        eligible=int(candidate.sum()),
        vote_sensitive=int((candidate & (ends[0] != ends[1])).sum()),
        bridge=chain,
        unresolved=remain,
        history=history,
        order=["simulated_only", "reference_only"],
        limits="Test prediction consistency only. First-parent paths compare existing predictions, not outcomes. At upstream and first, remaining simulated rules use the original v96 confidence. The final reference is the archived best classifier.",
    )
    for k, v in chain.items():
        print(k, v, flush=True)
    (fr.cv.REPORT / "vote_bridge.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
