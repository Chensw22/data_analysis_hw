"""Remove complete price bands from the training orders of a four-way vote."""

import json
import sys
import resource
import numpy as np
from experiments.local_d14 import four_vote as m
from experiments.local_d14.four_vote import up, u, CACHE, REPORT, profiles, sha256
from experiments.local_d14.roster_contrasts import FEES

PATH = CACHE / "excluded_price_99033d70.npz"


def bands(x):
    bill = np.nansum(x[FEES].to_numpy(float), axis=1)
    return np.log(np.maximum(bill, 1.0)) / np.log(1.02)


def jobs(x, y, g, ids):
    meta, tab, cell, _ = u.signature(x, y, g, ids)
    amt = bands(x)
    valid = tab.price_posterior.notna().to_numpy()
    spec = {k: meta[k] for k in ("ids", "group", "seed", "digest", "checkpoint", "source")}
    tables = (tab.drop(columns=["price_prior", "price_posterior"]), tab)
    parts = []
    for k in range(4):
        query = np.flatnonzero(valid & (np.floor(amt).astype(int) % 4 == k))
        near = (cell < 3) & (np.mod(amt - k + 0.15, 4) < 1.3)
        train = np.flatnonzero(~np.isin(g[: len(y)], g[near]))
        assert not np.intersect1d(g[train], g[query]).size
        # Independent check on the linear order, including wrap-around at each period.
        values = np.sort(amt[train[cell[train] < 3]])
        loc = np.searchsorted(values, amt[query])
        for offset in (-1, 0):
            nearest = values[(loc + offset).clip(0, len(values) - 1)]
            assert (abs(nearest - amt[query]) >= 0.15 - 1.0e-9).all()
        spec.update({f"train{k}": train, f"y{k}": y[train], f"query{k}": query})
        parts.append((train, query))
    up.equal(np.sort(np.concatenate([q for t, q in parts])), np.where(valid)[0])
    return tables, cell, parts, spec


def fit():
    import torch

    sys.path.insert(0, str(up.booking3.SOURCE / "packages"))
    from causilo.v1_5.execution import memory

    torch.set_num_threads(3)
    memory.EXECUTION_MEMORY_FRACTION = 0.12
    assert sha256(up.booking3.SOURCE / "model.safetensors") == up.booking3.WEIGHT
    x, y, g, ids = up.booking3.load_manifest()
    tables, cell, parts, spec = jobs(x, y, g, ids)
    if PATH.exists():
        with np.load(PATH) as f:
            for key, v in spec.items():
                up.equal(f[key], v)
            spec = dict(f)
    for k, (t, q) in enumerate(parts):
        for table in tables:
            name = f"model{k}_{table.shape[1]}"
            if name in spec:
                continue
            p = np.full(len(q), np.nan)
            for c in range(3):
                train = t[cell[t] == c]
                j = np.where(cell[q] == c)[0]
                p[j] = up.booking3.forecast(table.iloc[train], y[train], table.iloc[q[j]], 441)[:, 1]
                print(name, c, len(train), len(j), flush=True)
            assert ((p > 0) & (p < 1)).all()
            spec[name] = p
            spec["peak"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
            dest = PATH.with_suffix(".tmp.npz")
            np.savez_compressed(dest, **spec)
            dest.replace(PATH)


def evaluate(x, y, g, ids, valid, predict):
    _, _, parts, spec = jobs(x, y, g, ids)
    pred = np.full((4, len(g)), np.nan)
    with np.load(PATH) as z:
        for key, v in spec.items():
            up.equal(z[key], v)
        peak = int(z["peak"])
        for k, (t, q) in enumerate(parts):
            i, a, b = predict(t, q, True)
            up.equal(i, q)
            pred[:, q] = np.stack([z[f"model{k}_19"], z[f"model{k}_21"], a, b])
    up.equal(np.isfinite(pred).all(0), valid)
    return pred, peak


def compare(x, y, g, ids, predict, reg, valid, scores):
    i = np.where(valid[: len(y)])[0]
    parts = []
    original = []
    for key in up.PANELS:
        f, data = up.source(key, x, y, g, ids)
        inputs = m.labels(data, i)
        p = inputs[0][0]
        out = m.rules(*inputs, scores[:2, i], *scores[2:, i])
        parts.append((p, out[:1]))
        first = np.full((2, len(y)), np.nan)
        for k in np.unique(f):
            t, q = np.where(f != k)[0], np.where(f == k)[0]
            j, a, b = predict(t, q, True)
            first[:, j] = np.stack([a, b])
        proposal = m.rules(*inputs, reg[key][:, i], *first[:, i])[0]
        original.append((proposal >= 0.5) & (p < 0.5))
    original = np.stack(original)
    ref = json.loads((REPORT / "four_vote.json").read_text())
    for key, z in [("fixed", y[i]), ("harmed", 1 - y[i])]:
        up.equal((original * z).sum(1), ref["development"]["metrics"]["all"][key])
    rows = i[original.any(0)]
    selected = np.stack([(t[0] >= 0.5) & (p < 0.5) for p, t in parts]).any(0)
    split = {
        "all": up.selected(selected, y[i]),
        "new": up.selected(selected & ~original.any(0), y[i]),
        "both": up.selected(selected & original.any(0), y[i]),
    }
    assess = up.sleep_propensity.assess
    results, _ = assess(y[i], g[i], parts, ("main",))
    blocks = np.floor(bands(x)[i]).astype(int)
    money, _ = assess(y[i], blocks, parts, ("main",))
    print("held prices", split, flush=True)
    return rows, dict(
        by_order=results["main"],
        by_amount=money["main"],
        passengers=split,
        passed=bool(results["main"]["net"][1] > 0 and money["main"]["net"][1] > 0),
    )


def replay(x, y, g, ids, scores, valid):
    cell = profiles(x, g)[0]
    bounds = []
    coverage = []
    for k in range(5):
        tag = f"fold{k}"
        t, q = m.same_vote.get_rows(tag)
        assert not np.intersect1d(g[t], g[q]).size
        masked = np.full(len(y), -1)
        masked[t] = y[t]
        eta, raw, _ = m.same_vote.layers(tag, ids, masked, t, q)
        j = np.flatnonzero(valid[q])
        i = q[j]
        with np.load(CACHE / f"same_vote_{tag}.npz") as z:
            for name, v in dict(t=t, q=q, ids=ids[q], labels=y[t], raw=raw).items():
                up.equal(z[name], v)
            actions = m.sensitivity(
                eta, raw, z["stages"], z["inner"], scores[:2, i], *scores[2:, i], cell[q], j
            )
        delta = actions * (2 * y[i].astype(int) - 1)
        bounds.append([int(delta.min(0).sum()), int(delta.max(0).sum())])
        coverage.extend(i.tolist())
    assert len(coverage) == len(set(coverage)) == 3191
    total = np.sum(bounds, axis=0).tolist()
    print("historical bounds", total)
    return dict(n=len(coverage), by_fold=bounds, bounds=total)


def summary(rows, scores):
    p = scores[:, rows]
    return dict(
        n=len(rows),
        mean=round(float(p.mean()), 6),
        all50=int((p.min(0) >= 0.5).sum()),
        all60=int((p.min(0) >= 0.6).sum()),
        average50=int((p.mean(0) >= 0.5).sum()),
        by_model_mean=p.mean(1).round(5).tolist(),
    )


def run():
    ref = json.loads((REPORT / "four_vote.json").read_text())
    assert ref["advance"]
    x, y, g, ids = up.booking3.load_manifest()
    predict, reg, valid, _ = u.setup(x, y, g, ids)
    scores, peak = evaluate(x, y, g, ids, valid, predict)
    rows, stats = compare(x, y, g, ids, predict, reg, valid, scores)
    history = replay(x, y, g, ids, scores, valid)
    original = summary(rows, scores)
    test_rows = np.flatnonzero(np.isin(ids, ref["test"]["ids"]))
    up.equal(ids[test_rows], ref["test"]["ids"])
    assert test_rows.min() >= len(y) and len(test_rows) == 8 and len(rows) == 22
    test = summary(test_rows, scores)
    print(original, test)
    report = dict(
        protocol="99033d70",
        panels=up.PANELS,
        order=["mean", "lower", "upper"],
        models=["regional19", "regional21", "deck", "pooled"],
        cache=sha256(PATH),
        peak_mib=peak,
        held=stats,
        matched=history,
        original=original,
        test=test,
        advance=bool(stats["passed"] and history["bounds"][0] > 0 and test["average50"] >= 6),
        limits="All observations previously used in model development. Price exclusion applies to the four upgrade models. Old negative predictions retain their booking-held folds.",
    )
    (REPORT / "excluded_price.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    if "--fit" in sys.argv:
        fit()
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            run()
