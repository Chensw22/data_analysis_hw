"""Restore both fare views on the remaining 21 queries and re-evaluate fixed directional edits."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import fare_restore as fr
from experiments.local_d15.fare_restore import me, equal

PROTOCOL = "36e05496"
OUT = me.OUT.parent / PROTOCOL
FARES = me.REPORT / "receipt_prices.json"


def prices():
    import gc
    import torch
    from tabicl_routed_context_n23 import WEIGHT, DIGEST, infer

    torch.set_num_threads(2)
    root = me.mf.ROOT / "data/official"
    raw = pd.read_csv(root / "train.csv", usecols=lambda c: c != "Name")
    y = raw.pop("Transported").to_numpy(bool)
    n = len(y)
    x = pd.concat([raw, pd.read_csv(root / "test.csv", usecols=lambda c: c != "Name")], ignore_index=True)
    ids = x.PassengerId.to_numpy(str)
    group = ids.astype("U4")
    original = json.loads(fr.REPORT.read_text())
    assert me.sha(WEIGHT) == original["checkpoint"] == DIGEST
    features, active = fr.visible(x, group)
    OUT.mkdir(exist_ok=True)
    folds = []
    for k, t, q, new in me.plans(ids[:n]):
        with np.load(me.OUT.parent / "73038bba" / f"late{k}.npz") as z:
            ask = z["ask"]
            equal(ids[ask], z["ids"])
        assert np.isin(ask, new).all()
        full = np.r_[q, ask]
        assert not np.intersect1d(group[t], group[full]).size
        old, stats = fr.cached(k, ids, t, q, y[t])
        assert stats["sha256"] == original["folds"][k]["sha256"]
        labels = np.zeros(n, bool)
        labels[t] = y[t]
        dest = OUT / f"price{k}.npz"
        if not dest.exists():
            views = []
            for name in ("raw", "fine"):
                views.append(infer(features[name], labels, t, full, 5583))
                gc.collect()
                print(k, name, len(full), fr.peak(), flush=True)
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp, p=np.stack(views), ids=ids[full], train=t, labels=y[t], protocol=PROTOCOL
            )
            tmp.replace(dest)
        with np.load(dest) as z:
            for key, value in dict(ids=ids[full], train=t, labels=y[t], protocol=PROTOCOL).items():
                equal(value, z[key])
            p = z["p"]
        assert p.shape == (2, len(full)) and ((p >= 0) & (p <= 1)).all()
        same = p[:, : len(q)]
        err = np.max(abs(same - old), axis=1)
        changed = (same >= 0.5) != (old >= 0.5)
        print(k, err, changed.sum(1), flush=True)
        equal(same >= 0.5, old >= 0.5)
        np.testing.assert_allclose(same, old, rtol=0, atol=3e-5)
        folds.append(
            dict(
                fold=k,
                known=len(q),
                new=len(ask),
                eligible=int(active[ask].sum()),
                errors=err.tolist(),
                class_changes=changed.sum(1).tolist(),
                sha256=me.sha(dest),
                bytes=dest.stat().st_size,
            )
        )
    equal([sum(r[k] for r in folds) for k in ["known", "new"]], [8532, 21])
    out = dict(protocol=PROTOCOL, checkpoint=DIGEST, folds=folds, peak_mib=fr.peak())
    FARES.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


def complete(source, bundle, rb):
    from scipy.special import logit
    from experiments.local_d15 import remaining_vote as rv

    args, cell, live, _, flags, _ = source
    x, y, g, ids = args
    n = len(y)
    missing = flags[2]
    data, context, options = rb.fb.build(source)
    blocked, reserved = data[5]
    ctx = rb.roster(ids)
    pred, changes, err = rb.simulate(cell, ctx, context, y, g, ids, options[0])
    old = rv.report("receipt_ballot")
    assert old["changed_vs_fare"] == changes and old["max_error"] == err
    result = pred[0].copy()
    prior = np.r_[bundle[3]["historical"][2][0] >= 0.5, live[3]]
    result[:n][missing] = prior[:n][missing]
    equal(result[cell == 4], prior[cell == 4])
    designs = rb.rv.designs(ids)
    price = json.loads(FARES.read_text())
    assert price["protocol"] == PROTOCOL
    parts = []
    plans = list(me.plans(ids[:n]))

    def collect(full, lengths, eta, vote, stages, inner):
        k = len(parts)
        fold, t, q, new = plans[k]
        a, b, c = lengths
        ask = full[b:]
        equal(ask, new[missing[new]])
        equal(fold, k)
        equal(full[:a], q)
        t0, q0, m0, fare, _, bills = context[k]
        equal(t, t0)
        equal(q, q0)
        assert not blocked[ask].any() and not (cell[ask] == 4).any()
        path = OUT / f"price{k}.npz"
        assert me.sha(path) == price["folds"][k]["sha256"]
        queries = np.r_[q, ask]
        with np.load(path) as z:
            for key, val in dict(train=t, ids=ids[queries], labels=y[t], protocol=PROTOCOL).items():
                equal(z[key], val)
            raw, fine = z["p"]
        all_p, _ = me.extended(k, ids, y, t, q, new)
        m = all_p[pd.Index(np.r_[q, new]).get_indexer(queries)]
        equal(m[:a], m0)
        active = x.TotalPaid.gt(0).fillna(False).to_numpy(bool)[queries]
        next_vote = rb.fb.substitute(m, vote[np.r_[:a, b:c]], raw, fine, active)
        equal(next_vote[:a], fare)
        fees = rb.rv.refit(designs, y, t, queries)
        for z, old_values in zip(fees, bills, strict=True):
            np.testing.assert_allclose(z[:a], old_values, atol=1e-9, rtol=0)
        place = rb.placements(ctx, t, queries, y)
        conf = abs(logit(m.clip(0.003, 0.997)))
        both = rb.apply(next_vote, conf, fees, place, cell[queries] >= 4)[1]
        new_vote = vote.copy()
        new_vote[:a] = np.where(cell[q] == 4, vote[:a], both[:a])
        new_vote[b:] = both[a:]
        early = rb.ev.decision(eta[:a], new_vote[:a], stages[:, :a], inner[:, :, :a])
        equal(early, result[q])
        after = rb.ev.decision(eta, new_vote, stages, inner)
        previous = rb.ev.decision(eta, vote, stages, inner)
        equal(previous[b:], prior[ask])
        force = rb.fb.unconditional(eta, new_vote, stages, inner)
        blocked[ask] = force[b:]
        result[ask] = after[b:]
        parts.append(
            dict(
                fold=k,
                added=len(ask),
                fee_flips=int((both[a:] != vote[b:]).sum()),
                after_flips=int((after[b:] != previous[b:]).sum()),
                forced=int(force[b:].sum()),
            )
        )
        print("restored receipt", parts[-1], flush=True)

    completed, record = rv.recover(args, cell, *flags[:3], observe=collect)
    equal(completed[0], prior[:n])
    assert record == rv.report("remaining_vote")["folds"]
    equal(sum(d["added"] for d in parts), 21)
    equal(result[cell == 4], prior[cell == 4])
    equal((live[4] & ~reserved).sum(), 0)
    return prior, result, blocked, reserved, parts


def scope(bundle, proxy, blocked, reserved, inc):
    args, cell, live, checks, previous = bundle
    _, y, g, _ = args
    n = len(y)
    multi = np.bincount(g)[g[:n]] > 1
    out = {}
    for k, (r, p, s, _, f) in checks.items():
        if k == "test":
            prop, match, _, _ = inc.roster(args, cell, live, reserved, proxy[n:])
            assert not (prop & live[4]).any()
            out[k] = r, p, s, prop, match
        else:
            take = inc.scope(multi, cell[:n], r >= 0.5, p >= 0.5, proxy[:n], blocked)
            out[k] = r, p, s, take, f
    return args, cell, live, out, previous


def run():
    from experiments.local_d15 import party_panels as pp, receipt_ballot as rb, relative_party as rp

    source = rp.inc.inputs()
    bundle = rp.inputs(source)
    args, cell, live, checks, _ = bundle
    x, y, g, ids = args
    n = len(y)
    cols, sha = pp.extend(bundle, source[4][3])
    old, restored, blocked, reserved, parts = complete(source, bundle, rb)
    updated = scope(bundle, restored, blocked, reserved, rp.inc)
    control = scope(bundle, old, blocked, reserved, rp.inc)
    name, real, base, original, locked, first, last = live
    compare = (cell[n:] != 4) & ~locked

    def diff(ref):
        return (ref[n:] != real) & compare

    multi = np.bincount(g)[g[n:]] > 1
    gaps = [int(v.sum()) for ref in (old, restored) for v in (diff(ref), diff(ref) & multi)]
    equal(gaps, [94, 35, 53, 22])
    equal(old[n:], original)
    keep = cols["test"][0]
    prior = checks["test"][4] & keep
    equal([sum(prior), sum(checks["test"][3] & keep)], [70, 92])
    previous = rp.rv.report("personal_party")["packet"]
    path = rp.ev.ROOT / previous["file"]
    assert me.sha(path) == previous["sha256"]
    archived = pd.read_csv(path)
    equal(archived.PassengerId, name)
    equal(archived.Transported, np.where(prior, last, base))
    tags = 2 * cell[n:] + last

    def record(option, m):
        _, _, _, a, b = option[3]["test"]
        selected = m & b
        proposal = m & a
        tab = np.stack(
            [
                np.bincount(tags[mask], minlength=12)
                for mask in (proposal, selected, proposal & ~selected, selected & ~prior, prior & ~selected)
            ],
            axis=1,
        )
        return dict(
            proposed=int(sum(proposal)),
            selected=int(sum(selected)),
            omitted=int(sum(proposal & ~selected)),
            lost=int(sum(prior & ~selected)),
            added=int(sum(selected & ~prior)),
            by_cell=tab.tolist(),
        )

    common = {
        k: v[:1] & ((old[n:] == restored[n:]) if k == "test" else (old[:n] == restored[:n]))
        for k, v in cols.items()
    }
    stats = {}
    for label, option, select in (
        ("receipt", updated, cols),
        ("both", updated, common),
        ("guard", control, cols),
    ):
        result = record(option, select["test"][0])
        print(label, result, flush=True)
        score = rp.compare(option, select, (label,), panels=pp.PANELS)[label]
        equal([score["proxy"], score["changes"]], [result["proposed"], result["selected"]])
        lowest = {}
        for k in pp.PANELS:
            d = score[k]
            lowest[k] = dict(
                unsupported=max(d[m]["unsupported"] for m in ("cells", "direction")),
                lower=min(
                    d[m][unit]["interval"][0] for m in ("cells", "direction") for unit in ("booking", "block")
                ),
            )
        accepted = (
            score["passed"]
            and all(r["unsupported"] == 0 and r["lower"] > 0 for r in lowest.values())
            and result["omitted"] < 22
        )
        stats[label] = dict(roster=result, minimum=lowest, stats=score, passes=bool(accepted))
    chosen = updated[3]["test"][4] & keep
    equal(chosen & (real == last), np.zeros(len(real), bool))
    final = np.where(chosen, last, base)
    equal(final[locked], real[locked])
    equal(final[base != real], base[base != real])
    equal((final != real).sum(), 75 + sum(chosen))
    packet = rp.inc.kv.archive(name, final, stats["receipt"]["passes"], output=OUT / "receipt_personal.csv")
    report = dict(
        protocol=PROTOCOL,
        prices=me.sha(FARES),
        sources=sha,
        expanded=parts,
        reference=previous["sha256"],
        gaps_by_proxy=np.array(gaps).reshape(2, 2).tolist(),
        gap_columns=["all_unprotected_outside_earth_unpaid", "party_subset"],
        gap_rows=["original", "receipt"],
        change_columns=["proposed", "selected", "omitted", "added", "lost"],
        original=record(bundle, keep),
        results=stats,
        packet=packet,
        advance=packet["saved"],
        limits="The reconstructed decision sequences are approximations. Agreement with the uploaded predictions is not agreement with true outcomes. These are conditional incremental simulations, not leaderboard estimates.",
    )
    (me.REPORT / "receipt_complete.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    import sys

    with threadpool_limits(1):
        if sys.argv[1:] == ["--prices"]:
            prices()
        else:
            run()
