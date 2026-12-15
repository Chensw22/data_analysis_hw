"""Fill the last 21 historical proxy decisions without changing either candidate file."""

import json
import sys
import pandas as pd
import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import other_missing as om, party_risk as risk
from experiments.local_d15.other_missing import me, ev, sv, equal
from experiments.local_d15.party_risk import inc

PROTOCOL = "73038bba"
OUT = me.OUT.parent / PROTOCOL


def report(name):
    return json.loads((me.REPORT / (name + ".json")).read_text())


def calibrate():
    args, cell, missing = ev.stage.roster()
    x, y, g, ids = args
    source = report("other_missing")
    path = om.OUT / "combined.npz"
    assert me.sha(path) == source["sha256"]
    with np.load(path) as z:
        equal(z["ids"], ids[: len(y)])
        ranked, fold = z["ranked"], z["fold"]
    earth = om.hg.partitions(*args, missing)
    digest = om.od.du.signature(*args)[0]["digest"]
    for k, t, q, extra, ask, regional, checks in om.regions(args, cell):
        tag = f"fold{k}"
        equal(checks, source["folds"][k]["regions"])
        if k < 4:
            train, u, known, _, _ = earth[k]
            equal(train, t)
        else:
            u = q
            with np.load(sv.CACHE / f"same_vote_{tag}.npz") as z:
                known = z["raw"]
                equal(z["labels"], y[t])
        equal(u[: len(q)], q)
        full = np.r_[u, ask]
        equal(np.sort(full), np.flatnonzero(fold == k))
        equal(np.sort(full[len(q) :]), extra)
        assert not np.intersect1d(g[full], g[t]).size
        with np.load(om.OUT / f"cells{k}.npz") as z:
            for key, v in dict(ask=ask, ids=ids[ask], train=t, labels=y[t], digest=digest).items():
                equal(z[key], v)
            paid = z["table"][0]
        first, second = sv.global_scores(tag, t, ask, ids)
        raw = np.column_stack([known, np.stack([(first + second) / 2, regional, paid])])
        path = OUT / f"late{k}.npz"
        if not path.exists():
            p = sv.submit_replay.predict(x, g, ids, t, y[t], full, raw)
            stages = np.stack([p[name] for name in ev.et.STAGES])
            inner = ev.et.calibrate(x, g, ids, t, y[t], full, raw)
            np.testing.assert_allclose(p["ranked"], ranked[full], rtol=0, atol=1e-10)
            with np.load(ev.OUT / f"stage{k}.npz") as z:
                equal(z["u"], u)
                error = []
                for old, new in ((z["stages"], stages), (z["inner"], inner)):
                    original = new[..., : len(u)]
                    np.testing.assert_allclose(old, original, rtol=0, atol=1e-10)
                    error.append(abs(old - original).max())
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                temp,
                ask=ask,
                ids=ids[ask],
                first=first,
                stages=stages[:, len(u) :],
                inner=inner[:, :, len(u) :],
                errors=error,
                source=source["sha256"],
            )
            temp.replace(path)
        with np.load(path) as z:
            for key, v in dict(ask=ask, ids=ids[ask], first=first, source=source["sha256"]).items():
                equal(z[key], v)
            assert z["errors"].max() < 1e-10
            print(k, len(u), len(ask), z["errors"], flush=True)


def recover(args, cell, previous, earlier, missing, *, observe=None):
    _, y, g, ids = args
    refs = np.stack([previous, earlier])
    completed = refs.copy()
    records = []
    seen = np.zeros(len(y), bool)
    table = {name: report("remaining_" + name) for name in ("tabicl", "conformity", "causilo")}
    assert all(m["protocol"] == PROTOCOL for m in table.values())
    for k, t, q, new in me.plans(ids[: len(y)]):
        path = OUT / f"late{k}.npz"
        with np.load(path) as z, np.load(ev.OUT / f"stage{k}.npz") as s:
            ask = z["ask"]
            equal(ask, new[missing[new]])
            equal(z["ids"], ids[ask])
            equal(z["source"], report("other_missing")["sha256"])
            equal(s["t"], t)
            u = s["u"]
            equal(u[: len(q)], q)
            full = np.r_[u, ask]
            equal(np.sort(full), np.sort(np.r_[q, new]))
            assert not np.intersect1d(g[t], g[full]).size
            assert not seen[ask].any()
            seen[ask] = True
            m, entry = me.extended(k, ids, y, t, q, new)
            assert entry == report("mitra_extend")["folds"][k]
            all_rows = np.r_[q, new]
            loc = np.argsort(all_rows)
            j = loc[np.searchsorted(all_rows[loc], full)]
            equal(all_rows[j], full)
            m = m[j]
            m0 = m[: len(u)]
            v = ev.rv.ballots(cell[u] == 4, m0, m0, m0, s["scores"], s["values"])[ev.kv.MAIN]
            vote = np.r_[v, m[len(u) :] >= 0.5]
            equal(vote[cell[full] != 4], m[cell[full] != 4] >= 0.5)
            assert me.sha(OUT / f"tab{k}.npz") == table["tabicl"]["folds"][k]["sha256"]
            assert me.sha(OUT / f"conf{k}.npz") == table["conformity"]["folds"][k]["sha256"]
            for c in table["causilo"]["checks"]:
                if c["fold"] != k:
                    continue
                cluster = c["cluster"]
                part = OUT / f"caus{k}_{cluster}.npz"
                assert me.sha(part) == c["sha256"]
                with np.load(part) as piece, np.load(OUT / f"caus{k}.npz") as cache:
                    idx = np.searchsorted(ask, piece["ask"])
                    equal(ask[idx], piece["ask"])
                    equal(cache["ordinary" if cluster == -1 else "eight"][idx], piece["p"])
            eta = s["eta"]
            if len(u) > len(q):
                eta = np.r_[eta, ev.added_eta(k, ids, u[len(q) :], s["first"][len(q) :])]
            updated = np.r_[eta, ev.added_eta(k, ids, ask, z["first"], directory=OUT)]
            first = np.r_[s["first"], z["first"]]
            stages = np.concatenate((s["stages"], z["stages"]), axis=-1)
            inner = np.concatenate((s["inner"], z["inner"]), axis=-1)

            def decide(scores, length):
                return ev.decision(scores[:length], vote[:length], stages[:, :length], inner[:, :, :length])

            changed = []
            for r, scores in enumerate((updated, logit(first))):
                old = decide(scores, len(u))
                old[: len(q)] = decide(scores, len(q))
                equal(old, refs[r, u])
                enlarged = decide(scores, len(full))
                completed[r, ask] = enlarged[len(u) :]
                changed.append(int((old != enlarged[: len(u)]).sum()))
            if observe is not None:
                observe(full, (len(q), len(u), len(full)), updated, vote, stages, inner)
            records.append(
                dict(
                    fold=k,
                    training=len(t),
                    known=len(u),
                    added=len(ask),
                    max_stage_and_inner_errors=z["errors"].tolist(),
                    old_decisions_affected=changed,
                    positive=completed[:, ask].sum(1).tolist(),
                    late_sha256=me.sha(path),
                )
            )
            print("expanded", records[-1], flush=True)
    equal(seen, missing)
    equal(completed[:, ~seen], refs[:, ~seen])
    equal([seen.sum(), len(np.unique(g[: len(y)][seen]))], [21, 21])
    return completed, records


def evaluate(source, prepared, completed):
    args, cell, live, panels, flags, _ = source
    _, y, g, _ = args
    previous, earlier, missing, blocked, reserve, old = flags
    info, _, packet, target, unit, bins, extra = prepared
    _, _, targets, summary = inc.roster(args, cell, live, reserve, live[3])
    equal(targets, target[12:])
    assert summary == packet["test"]
    early_targets = inc.roster(args, cell, live, reserve, old)[2]
    # The original price protection requires a negative ranked decision and
    # both regional estimates at or above 0.60. One missing condition suffices.
    equal(blocked[missing].sum(), 0)
    for k in range(5):
        with np.load(om.OUT / f"cells{k}.npz") as cells:
            i = cells["ask"]
            equal(i, np.flatnonzero(missing & (panels["historical"][0] == k)))
            assert not ((cell[i] < 3) & ~panels["historical"][1][i] & (cells["table"][1] >= 0.60)).any()
    before = inc.evaluate(y, g, cell, panels, previous, missing, blocked, targets)
    assert before == packet["stats"]
    history = {"historical": panels["historical"]}
    assert (
        inc.evaluate(y, g, cell, history, earlier, missing, blocked, early_targets)
        == packet["early"]["stats"]
    )
    assert risk.evaluate(*prepared) == report("party_risk")
    print("Previous estimates verified", flush=True)
    now, early = completed
    no_missing = np.zeros_like(missing)
    new_info = (*info[:4], now, no_missing, *info[6:])
    after = inc.evaluate(y, g, cell, panels, now, no_missing, blocked, targets)
    contrast = inc.evaluate(y, g, cell, history, early, no_missing, blocked, early_targets)
    comparison = risk.evaluate(new_info, panels, dict(packet, stats=after), target, unit, bins, extra)
    audit = {}
    for key, (_, first, last) in panels.items():
        use = inc.scope(info[3], info[2], first, last, now, blocked) & missing
        a = after[key]
        b = before[key]
        fixed = int((use & (last == y)).sum())
        lost = int((use & (last != y)).sum())
        equal([a["fixed"], a["harmed"], a["uncovered_charge"]], [b["fixed"] + fixed, b["harmed"] + lost, 0])
        equal(np.sum(a["net_by_split"]) - np.sum(b["net_by_split"]), b["uncovered_charge"] + fixed - lost)
        # The pessimistic comparison already counted all possible losses.
        # Check individually by bin, including bins with no remaining support.
        for mode in ("cells", "direction"):
            original = np.array(b[mode]["cells"])
            revised = np.array(a[mode]["cells"])
            equal(original[:, 2:], revised[:, 2:])
            assert (original[:, 0] <= revised[:, 0]).all() and (original[:, 1] >= revised[:, 1]).all()
            assert a[mode]["point"] >= b[mode]["point"]
        audit[key] = dict(
            worst_case_cost=b["uncovered_charge"],
            repaired=fixed,
            harmed=lost,
            untouched=int(missing.sum() - use.sum()),
        )
    return after, contrast, comparison, audit


def run():
    source = inc.inputs()
    args, cell, live, panels, flags, hashes = source
    packet = report("extended_full")["packet"]
    parent = ev.ROOT / packet["file"]
    assert me.sha(parent) == packet["sha256"]
    file = pd.read_csv(parent)
    equal(file.PassengerId, live[0])
    equal(file.Transported, live[2])
    completed, records = recover(args, cell, *flags[:3])
    prepared = risk.prepare(source)
    stats, early, rates, audit = evaluate(source, prepared, completed)
    print(audit, "promote", rates["promote"], flush=True)
    out = dict(
        protocol=PROTOCOL,
        sources=hashes,
        old=inc.PROTOCOL,
        risk=risk.PROTOCOL,
        original_sha256=packet["sha256"],
        candidate_sha256=rates["source"],
        unchanged=8672,
        new=21,
        comparisons=["reconstructed", "early"],
        folds=records,
        added_effect=audit,
        stats=stats,
        early=early,
        results=rates["results"],
        promote=rates["promote"],
        limits="Historical decisions approximate the earlier vote. Leave-out scores share training labels across partitions. Transferred group rates and shared booking outcomes are model assumptions, not test accuracy.",
    )
    (me.REPORT / "remaining_vote.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        if sys.argv[1:] == ["--calibrate"]:
            calibrate()
        else:
            run()
