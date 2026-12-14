"""Check an upward correction using the regional and two-state deck models."""

import sys
import resource
import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import deck_regional as dr, same_vote, upward_prices as up
from experiments.local_d14.roster_contrasts import CACHE, REPORT, profiles, sha256

PATH = CACHE / "matched_deck_4378d4dc.npz"
PLAIN = CACHE / "matched_raw_4f32ddbb.npz"
ARMS = ("both", "both70", "regional", "joint", "old")
PROTOCOL = "4378d4dc"


def signature(x, y, g, ids):
    cell = profiles(x, g)[0]
    tabs, digest, _ = dr.ar.tables(x, g)
    tab = tabs[1]
    assert sha256(dr.PATH) == json.loads((REPORT / "deck_regional.json").read_text())["sha256"]
    with np.load(dr.PATH) as f:
        up.equal(f["ids"], ids)
        tab[["price_prior", "price_posterior"]] = f["columns"]
    meta = dict(
        ids=ids, group=g, seed=441, digest=digest, checkpoint=up.booking3.WEIGHT, source=sha256(dr.PATH)
    )
    jobs = []
    for k in range(5):
        t, q = same_vote.get_rows(f"fold{k}")
        assert not np.intersect1d(g[t], g[q]).size
        train = t[cell[t] < 3]
        query = q[cell[q] < 3]
        meta.update({f"t{k}": train, f"q{k}": query, f"y{k}": y[train]})
        jobs.append((train, query))
    return meta, tab, cell, jobs


def fit(plain=False):
    import torch

    sys.path.insert(0, str(up.booking3.SOURCE / "packages"))
    from causilo.v1_5.execution import memory

    torch.set_num_threads(3)
    memory.EXECUTION_MEMORY_FRACTION = 0.12
    assert sha256(up.booking3.SOURCE / "model.safetensors") == up.booking3.WEIGHT
    x, y, g, ids = up.booking3.load_manifest()
    meta, tab, cell, jobs = signature(x, y, g, ids)
    assert tab.shape == (len(ids), 21)
    path = PLAIN if plain else PATH
    if plain:
        tab = tab.drop(columns=["price_prior", "price_posterior"])
        assert tab.shape[1] == 19
        meta["cols"] = 19
    if path.exists():
        with np.load(path) as f:
            for name, value in meta.items():
                up.equal(value, f[name])
            meta = dict(f)
    for k, (t, q) in enumerate(jobs):
        key = f"p{k}"
        if key in meta:
            continue
        p = np.full(len(q), np.nan)
        for c in range(3):
            train = t[cell[t] == c]
            j = np.where(cell[q] == c)[0]
            p[j] = up.booking3.forecast(tab.iloc[train], y[train], tab.iloc[q[j]], 441)[:, 1]
            print(k, c, len(train), len(j), flush=True)
        assert ((p > 0) & (p < 1)).all()
        meta[key] = p
        meta["peak"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
        dest = path.with_suffix(".tmp.npz")
        np.savez_compressed(dest, **meta)
        dest.replace(path)


def vote(base, root, raw, paid, food, reg, joint, old=None):
    eligible = np.maximum.reduce([base, root, raw[0], raw[1], paid, food]) < 0.5
    both = np.minimum(reg, joint)
    candidates = [
        (both >= 0.6, (joint + reg) / 2),
        (both >= 0.7, (joint + reg) / 2),
        (reg >= 0.6, reg),
        (joint >= 0.6, joint),
    ]
    if old is not None:
        a, b = old
        candidates.append((np.minimum(a, b) >= 0.6, (a + b) / 2))
    return np.stack([np.where(eligible & use, value, base) for use, value in candidates])


def setup(x, y, g, ids):
    from experiments.local_d14 import deck_slopes as ds

    rows, data, context, ref = ds.setup(x, g)
    check, prior = up.pooled_states.design(x, g)
    up.equal(check, rows)
    reg, valid, _ = dr.scores(x, y, g, ids)
    up.equal(np.setdiff1d(rows, rows[context[0]]), np.flatnonzero(valid))

    def predict(t, q, full=False):
        tr = np.flatnonzero(np.isin(rows, t))
        j = np.flatnonzero(np.isin(rows, q) & valid[rows])
        assert not np.intersect1d(g[t], g[q]).size
        assert not np.intersect1d(g[rows[tr]], g[rows[j]]).size
        labels = y[rows[tr]]
        init = ds.d.ps.coefficients(data, tr, labels, "conditional")[0]
        joint = ds.d.train_track(data, context, tr, j, labels, init)
        old = up.pooled_states.fit(prior, tr, j, labels, "joint")[0] if full else None
        return rows[j], joint, old

    return predict, reg, valid, ref


def official(x, y, g, ids, predict, reg, valid):
    n = len(y)
    _, inputs = up.source("test", x, y, g, ids)
    base, root, raw, paid, food = inputs
    j, s, b = predict(np.arange(n), np.arange(n, len(g)), True)
    active = j - n
    up.equal(active, np.where(valid[n:])[0])
    p = base[active]
    result = vote(
        p,
        root[active],
        np.array(raw)[:, active],
        paid[active],
        food[active],
        reg["test"][1, j],
        s,
        (reg["test"][0, j], b),
    )
    chosen = (result >= 0.5) != (p >= 0.5)
    assert (p[chosen.any(0)] < 0.5).all()
    assert not np.any(chosen[:, (p >= 0.5) != (root[active] >= 0.5)])
    old = json.loads((REPORT / "upward_prices.json").read_text())["test"]["ids"]
    up.equal(np.isin(ids[j], old), chosen[-1])
    rows = j[chosen[0]]
    print("test", chosen.sum(1), "common", np.sum(chosen[0] & chosen[-1]), flush=True)
    return rows, dict(
        count=chosen.sum(1).tolist(),
        common_old=int((chosen[0] & chosen[-1]).sum()),
        ids=ids[rows].tolist(),
        joint=s[chosen[0]].round(6).tolist(),
        regional=reg["test"][1, rows].round(6).tolist(),
    )


def development(x, y, g, ids, predict, reg, valid, ref, test):
    i = np.flatnonzero(valid[: len(y)])
    parts = []
    refits = []
    for ix, key in enumerate(up.PANELS):
        f, inputs = up.source(key, x, y, g, ids)
        base, root, raw, paid, food = inputs
        joint, old = np.full((2, len(y)), np.nan)
        for k in np.unique(f):
            t, q = np.flatnonzero(f != k), np.flatnonzero(f == k)
            j, s, b = predict(t, np.r_[q, test], True)
            up.equal(j, np.r_[q[valid[q]], test])
            u = q[valid[q]]
            joint[u], old[u] = s[: len(u)], b[: len(u)]
            refits.append(s[len(u) :])
        assert ((joint[i] >= 0.5) == y[i]).sum() == ref["correct"][ix][2]
        p = base[i]
        out = vote(
            p,
            root[i],
            np.array(raw)[:, i],
            paid[i],
            food[i],
            reg[key][1, i],
            joint[i],
            (reg[key][0, i], old[i]),
        )
        parts.append((p, out))
    assess = up.sleep_propensity.assess
    metrics, passed = assess(y[i], g[i], parts, ARMS)
    price = x.TotalPaid.to_numpy()[i]
    assert np.isfinite(price).all() and (price > 0).all()
    band = np.floor(np.log(price) / np.log(1.02)).astype(int)
    blocks, _ = assess(y[i], band, [(p, out[:1]) for p, out in parts], ARMS[:1])
    selected = np.stack([(a >= 0.5) != (b >= 0.5) for b, a in parts])
    assert not np.any(selected & np.stack([b >= 0.5 for b, a in parts])[:, None])
    current = selected[:, 0].sum(0)
    former = selected[:, -1].sum(0)
    summary = {
        name: up.selected(v, y[i])
        for name, v in {
            "any": current > 0,
            "frequent": current >= 3,
            "joint_old": (current > 0) & (former > 0),
            "new_only": (current > 0) & (former == 0),
            "old_only": (current == 0) & (former > 0),
        }.items()
    }
    print(summary, flush=True)
    values = np.stack(refits)
    assert values.shape == (20, len(test))
    return dict(
        n=len(i),
        metrics=metrics,
        price_blocks=blocks,
        pass_primary=bool(passed and blocks["both"]["net"][1] > 0),
        passengers=summary,
    ), dict(refits_60=(values >= 0.6).sum(0).tolist(), refits_50=(values >= 0.5).sum(0).tolist())


def history(x, y, g, ids, predict, valid):
    from experiments.local_d14 import cabin_exposure as ce

    meta, _, cell, jobs = signature(x, y, g, ids)
    counts = {}
    coverage = []
    peak = 0
    with np.load(PATH) as z:
        for key, v in meta.items():
            up.equal(z[key], v)
        peak = int(z["peak"])
        for k, (t, q, parents, stages, inner) in enumerate(ce.sources("matched", x, y, g, ids)):
            j, p, _ = predict(t, q)
            u = np.flatnonzero(valid[q])
            up.equal(j, q[u])
            with np.load(CACHE / f"same_vote_fold{k}.npz") as a:
                up.equal(a["t"], t)
                up.equal(a["q"], q)
                raw = a["raw"]
            r = jobs[k][1]
            up.equal(r[valid[r]], j)
            reg = z[f"p{k}"][valid[r]]
            assert np.all((reg > 0) & (reg < 1))
            coverage.extend(j.tolist())
            blend = (raw[0] + raw[1]) * 0.5
            paid = np.where(cell[q] < 2, (blend + raw[2]) * 0.5, blend)
            for name, parent in parents.items():
                base = up.extra.decisions(np.zeros(len(q), int), stages, inner, parent)[0]
                out = vote(base[u], parent[u], raw[:, u], paid[u], stages[-1, u], reg, p)[0]
                yes = (out >= 0.5) & (base[u] < 0.5)
                counts.setdefault(name, []).append(up.selected(yes, y[j]))
    assert len(coverage) == len(set(coverage))
    result = {key: {v: sum(k[v] for k in rows) for v in ("fixed", "harmed")} for key, rows in counts.items()}
    print("history", len(coverage), result, flush=True)
    return dict(
        n=len(coverage),
        peak_mib=peak,
        by_fold=counts,
        overall=result,
        cache_sha256=sha256(PATH),
        positive=bool(all(v["fixed"] > v["harmed"] for v in result.values())),
    )


def run():
    x, y, g, ids = up.booking3.load_manifest()
    predict, reg, valid, ref = setup(x, y, g, ids)
    test, info = official(x, y, g, ids, predict, reg, valid)
    dev, stability = development(x, y, g, ids, predict, reg, valid, ref, test)
    matched = history(x, y, g, ids, predict, valid)
    print(stability)
    report = dict(
        protocol=PROTOCOL,
        arms=ARMS,
        panels=up.PANELS,
        order=["mean", "lower", "upper"],
        development=dev,
        matched=matched,
        test=info | stability,
        advance=dev["pass_primary"] and matched["positive"],
        limits="Previously inspected development labels. Historical votes are proxies. New calibrations share price inputs and all folds use overlapping training subjects.",
    )
    (REPORT / "deck_upward.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    if "--plain" in sys.argv:
        fit(plain=True)
    elif "--fit" in sys.argv:
        fit()
    else:
        with threadpool_limits(1):
            run()
