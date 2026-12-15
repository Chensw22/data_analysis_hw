"""Complete independent historical-fold forecasts without changing their training bookings."""

import json
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import historical_gap as hg, other_down as od
from experiments.local_d15.other_down import ev, fr, me, equal, sv

PROTOCOL = "b20f7d3c"
OUT = me.OUT.parent / PROTOCOL


def regions(args, cell):
    x, y, g, ids = args
    OUT.mkdir(exist_ok=True)
    for k, t, q, extra in me.plans(ids[: len(y)]):
        ask = extra[cell[extra] != 4]
        equal(len(ask), [8, 2, 5, 5, 1][k])
        assert not np.intersect1d(g[t], g[np.r_[q, extra]]).size
        d, route = hg.distances(x, t, np.r_[q, ask])
        old, add = route[: len(q)], route[len(q) :]
        tag = f"fold{k}"
        pred = np.full(len(ask), np.nan)
        logs = []
        for c in range(6):
            train = np.sort(t[np.argsort(d[:, c], kind="stable")[:2048]])
            with np.load(sv.ORDINARY / f"{tag}_cluster{c}.npz") as s:
                equal(s["train"], train)
                equal(s["query"], q[old == c])
            j = add == c
            if j.any():
                pred[j], info = hg.regional(tag, c, train, ask[j], directory=OUT)
                logs.append(info)
        assert np.isfinite(pred).all() and np.all((pred > 0) & (pred < 1))
        yield k, t, q, extra, ask, pred, logs


def reconstruct(args, cell, context, known):
    x, y, g, ids = args
    n = len(y)
    registered = x.Deck.notna().to_numpy(bool)
    fixed, _ = fr.rn.recover(x, ids)
    pairs = list(zip(*(fr.rn.material(z, g, cell, registered) for z in (x, fixed)), strict=True))
    design = np.c_[
        fr.booking3_eval.inputs(x, g)[0],
        x.CabinNumber.to_numpy(),
        x.Side.eq("S").fillna(False).to_numpy(float),
    ]
    tag, _, _, _ = od.du.signature(*args)
    base, pred = np.full((2, n), np.nan)
    folds = np.full(n, -1)
    reports = []
    _, old_rank, old_final, _, other, missing = known
    earth = hg.partitions(*args, ev.stage.roster()[-1])
    with np.load(od.du.PLAIN) as paid:
        for k, t, q, extra, ask, regional, checks in regions(args, cell):
            key = f"fold{k}"
            if k < 4:
                tr, u, raw, _, _ = earth[k]
                equal(tr, t)
            else:
                u = q
                with np.load(sv.CACHE / f"same_vote_{key}.npz") as z:
                    raw = z["raw"]
            equal(np.sort(np.r_[u[len(q) :], ask]), extra)
            full = np.r_[u, ask]
            assert (folds[full] == -1).all() and not np.intersect1d(g[full], g[t]).size
            folds[full] = k
            price = np.full(len(full), np.nan)
            equal(q[cell[q] < 3], paid[f"q{k}"])
            price[np.flatnonzero(cell[q] < 3)] = paid[f"p{k}"]
            price[np.flatnonzero(cell[q] == 3)] = od.region(k, t, q, ids, y, cell, tag["digest"])[0]
            with np.load(OUT / f"cells{k}.npz") as z:
                for v, expected in dict(
                    ask=ask, ids=ids[ask], train=t, labels=y[t], digest=tag["digest"]
                ).items():
                    equal(z[v], expected)
                paid_pred, price[len(u) :] = z["table"]
                audit = z["audit"].tolist()
            equal(np.isfinite(price), cell[full] < 4)
            first, second = sv.global_scores(key, t, ask, ids)
            new = np.stack([0.5 * (first + second), regional, paid_pred])
            raw = np.column_stack((raw, new))
            stages = sv.submit_replay.predict(x, g, ids, t, y[t], full, raw)
            teacher = fr.booking3_eval.inner_teacher(design[t], g[t], y[t], np.arange(len(t)))
            delta = fr.rn.offsets(pairs, t, full, y[t], teacher)[0][0]
            errors = []
            with np.load(ev.OUT / f"stage{k}.npz") as z:
                equal(z["u"], u)
                stored = [*z["stages"], z["ranked"], z["shift"]]
                current = [*(stages[m] for m in ev.et.STAGES), stages["ranked"], delta]
                for value, truth in zip(current, stored, strict=True):
                    errors.append(float(np.max(abs(value[: len(u)] - truth))))
                    np.testing.assert_allclose(value[: len(u)], truth, atol=1e-10, rtol=0)
            order = np.argsort(full)
            rev = np.argsort(order)
            aligned, bills = od.estimates(context, t, full[order], y[t], price[order])
            base[full] = stages["ranked"]
            pred[full] = od.final_score(
                raw, base[full], stages["food_density"], delta, aligned[rev], bills[rev]
            )
            reports.append(
                dict(
                    fold=k,
                    train=len(t),
                    original=len(u),
                    added=len(ask),
                    stage_errors=errors,
                    regions=checks,
                    cells=audit,
                )
            )
            print("expanded", k, len(t), len(full), errors, flush=True)
    assert (folds >= 0).all() and np.isfinite(pred).all() and np.isfinite(base).all()
    equal(old_rank[other], base[other] >= 0.5)
    equal(old_final[other], pred[other] >= 0.5)
    idx, f, _, _, _, _, expected = ev.held(args, cell, False)
    equal(folds[idx], f)
    equal(pred[idx] >= 0.5, expected)
    equal(((pred[~missing] >= 0.5) == y[~missing]).sum(), 7455)
    for k in range(5):
        equal(
            np.flatnonzero(folds == k),
            np.sort(np.r_[idx[f == k], np.flatnonzero((cell[:n] != 4) & (folds == k))]),
        )
        assert not np.intersect1d(g[:n][folds == k], g[:n][folds != k]).size
    path = OUT / "combined.npz"
    data = dict(ids=ids[:n], fold=folds, ranked=base, combined=pred)
    if not path.exists():
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(path)
    with np.load(path) as z:
        for field, value in data.items():
            equal(z[field], value)
    return base, pred, folds, reports, me.sha(path)


def quality(args, p, folds, missing):
    from experiments.local_d15 import scale_mix as sm

    _, y, g, ids = args
    f, final, _, sha = fr.sc.inputs(y, g, ids)
    with np.load(fr.tw.OUT / "replay.npz") as z:
        votes = np.vstack(list(sm.vote_groups(z, y, g, ids, f).values()))
    valid = np.isfinite(votes)
    same = (votes >= 0.5) == y
    hard = ~(valid & same).any(0)
    safe = ~(valid & ~same).any(0)
    equal([len(votes), hard.sum()], [26, 674])
    two = final[1:].mean(0)
    three = (two * 2 + p) / 3
    parts = [(two, np.stack([three, p]))]

    def measure(groups):
        return fr.cv.up.sleep_propensity.assess(y, groups, parts, ("three", "history"))[0]

    order = measure(g)
    block = measure((g - 1) // 128)
    hit = (p >= 0.5) == y
    old = (two >= 0.5) == y
    new = (three >= 0.5) == y
    equal(old.sum(), 7500)
    info = dict(
        rows=len(y),
        added_correct=int(hit[missing].sum()),
        correct=int(hit.sum()),
        fold_correct=np.bincount(folds, weights=hit).astype(int).tolist(),
        two_correct=int(old.sum()),
        three_correct=int(new.sum()),
        orders=order,
        blocks=block,
        new_vote_recovers=int(hit[hard].sum()),
        new_vote_breaks=int((~hit[safe]).sum()),
        remaining_unanimous=int((~hit[hard]).sum()),
        three_recovers=int(new[hard].sum()),
        three_breaks=int((~new[safe]).sum()),
        sources=sha,
    )
    print({k: v for k, v in info.items() if k not in ("orders", "blocks", "sources")}, flush=True)
    return info


def run():
    args, cell, _ = ev.stage.roster()
    x, y, g, ids = args
    context = od.bank(x, g, ids)
    live, _ = od.test(args, cell, context)
    held, _ = od.history(args, cell, context)
    missing = held[-1]
    base, pred, folds, logs, sha = reconstruct(args, cell, context, held)
    changed = missing & ((base >= 0.5) != (pred >= 0.5))
    harm = changed & ((pred >= 0.5) != y)
    prev = json.loads((me.REPORT / "other_down.json").read_text())
    revised = od.evaluate(y, g, cell, (*held[:-1], harm), live, audit_only=True)
    equal(revised["packet"]["sha256"], prev["packet"]["sha256"])
    equal(revised["test"], prev["test"])
    equal(np.array(revised["train"])[:, :2], np.array(prev["train"])[:, :2])
    summary = quality(args, pred, folds, missing)
    report = dict(
        protocol=PROTOCOL,
        sha256=sha,
        folds=logs,
        cell_audit=["feature_set", "region", "support", "new", "controls", "max_delta"],
        quality=summary,
        prior=od.PROTOCOL,
        eligible_down=int((changed & (pred < 0.5)).sum()),
        eligible_up=int((changed & (pred >= 0.5)).sum()),
        train=revised["train"],
        test=revised["test"],
        results=revised["results"],
        limits="The recovered combined model is evaluated on all bookings. The legacy vote remains unavailable for the 21 additions. Only harmful eligible edits are charged. Prior selection used development labels. No external outcomes or upload.",
    )
    (me.REPORT / "other_missing.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        if sys.argv[1:] == ["--regions"]:
            args, cell, _ = ev.stage.roster()
            list(regions(args, cell))
        else:
            run()
