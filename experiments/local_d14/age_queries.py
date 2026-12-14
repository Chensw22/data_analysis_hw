"""Average a fixed regional predictor over integer ages within the same registration band."""

import argparse
import json
import resource
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.earth_d14.worker import split
from experiments.local_d14 import booking3
from experiments.local_d14.roster_contrasts import CACHE, REPORT, profiles

OUT = CACHE / "age_queries_5c112688"
KEYS = ("aligned", "new", "block")
ARMS = ("average", "middle", "shifted")
equal = np.testing.assert_array_equal


def indices(key, g, n, k):
    if key == "aligned":
        return split("fresh" + str(k))
    return booking3.split(g, n, k, blocked=key == "block", seed=20270119 if key == "new" else None)


def expansions(age):
    observed = np.isfinite(age)
    year = np.where(observed, age, -1).astype(int)
    assert np.array_equal(year[observed], age[observed])

    def bounds(shift):
        edges = np.r_[-1, 0, 1, 5 + shift, 13, 18 + shift, np.arange(25, 80, 5) + shift, 80]
        idx = np.searchsorted(edges, year, side="right")
        return edges[idx - 1], edges[idx]

    low, high = bounds(0)
    a, b = bounds(2)
    start = np.minimum(low, a)
    size = np.maximum(high, b) - start
    row = np.repeat(np.arange(len(age)), size)
    value = start[row] + np.arange(len(row)) - np.repeat(size.cumsum() - size, size)
    assert np.all((year >= low) & (year < high) & (year >= a) & (year < b))
    masks = (
        (value >= low[row]) & (value < high[row]),
        value == (low[row] + high[row] - 1) // 2,
        (value >= a[row]) & (value < b[row]),
    )
    return row, value, masks, year


def forecast(x, y, t, q):
    age = x.Age.iloc[q].to_numpy()
    row, value, masks, year = expansions(age)
    extra = value != year[row]
    # Keep the original queries first. A final partial batch can have extra rows.
    query = x.iloc[np.r_[q, q[row[extra]]]].copy()
    query.iloc[len(q) :, query.columns.get_loc("Age")] = value[extra]
    p = booking3.forecast(x.iloc[t], y[t], query, 441)[:, 1]
    raw = p[: len(q)]
    all_scores = raw[row].copy()
    all_scores[extra] = p[len(q) :]
    variants = []
    for use in masks:
        count = np.bincount(row[use], minlength=len(q))
        assert (count > 0).all()
        variants.append(np.bincount(row[use], weights=all_scores[use], minlength=len(q)) / count)
    scores = np.stack((raw, *variants))
    equal(scores[:, year < 1], np.tile(raw[year < 1], (4, 1)))
    return scores, len(p)


def worker(key):
    import torch

    sys.path.insert(0, str(booking3.SOURCE / "packages"))
    from causilo.v1_5.execution import memory

    torch.set_num_threads(3)
    memory.EXECUTION_MEMORY_FRACTION = 0.12
    assert booking3.sha256(booking3.SOURCE / "model.safetensors") == booking3.WEIGHT
    x, y, g, ids = booking3.load_manifest()
    assert x.shape[1] == 15 and "Transported" not in x
    active = profiles(x, g)[0] == 4
    start = time.monotonic()
    OUT.mkdir(exist_ok=True)
    for k in range(3 if key == "new" else 4):
        a, b = indices(key, g, len(y), k)
        t, q = a[active[a]], b[active[b]]
        assert a.max() < len(y) and not np.intersect1d(g[a], g[b]).size
        scores, size = forecast(x, y, t, q)
        peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
        np.savez_compressed(
            OUT / f"{key}{k}.npz",
            ids=ids[q],
            q=q,
            t=t,
            labels=y[t],
            seed=441,
            weights=booking3.WEIGHT,
            scores=scores,
            peak=peak,
            queries=size,
        )
        print(key, k, len(t), len(q), size, peak, "MiB", round(time.monotonic() - start, 1), "s", flush=True)


def compare(key, x, y, g, ids):
    from experiments.local_d14 import late_transfer, booking3_eval, payer_increment

    fold, parent, _ = late_transfer.inputs(key, ids, g, len(y))
    cell = profiles(x, g)[0]
    i = np.flatnonzero(cell[: len(y)] == 4)
    pred = np.full((4, len(y)), np.nan)
    peaks = []
    sizes = []
    err = []
    for k in np.unique(fold):
        a, b = indices(key, g, len(y), k)
        equal(a, np.flatnonzero(fold != k))
        equal(b, np.flatnonzero(fold == k))
        t, q = a[cell[a] == 4], b[cell[b] == 4]
        assert not np.intersect1d(g[t], g[q]).size
        with np.load(OUT / f"{key}{k}.npz") as z:
            for field, value in dict(
                t=t, q=q, ids=ids[q], labels=y[t], seed=441, weights=booking3.WEIGHT
            ).items():
                equal(z[field], value)
            pred[:, q] = z["scores"]
            peaks.append(int(z["peak"]))
            sizes.append(int(z["queries"]))
        if key == "aligned":
            frozen = payer_increment.local("fresh" + str(k), a, b, y, g, ids, cell)[0][cell[b] == 4]
            err.append(float(np.max(abs(frozen - pred[0, q]))))
            equal(frozen >= 0.5, pred[0, q] >= 0.5)
            np.testing.assert_allclose(frozen, pred[0, q], rtol=0, atol=2e-6)
    base = pred[0, i]
    assert np.isfinite(pred[:, i]).all()
    r = dict(
        count=len(i),
        orders=len(np.unique(g[i])),
        queries=sum(sizes),
        peak_mib=max(peaks),
        max_reference_error=max(err) if err else None,
        correct=int(np.sum((base >= 0.5) == y[i])),
    )
    wrong = ((base >= 0.5) != y[i]) & ((parent[i] >= 0.5) != y[i])
    right = ((base >= 0.5) == y[i]) & ((parent[i] >= 0.5) == y[i])
    r.update(common_wrong=int(wrong.sum()), common_right=int(right.sum()))
    for name, score in zip(ARMS, pred[1:, i], strict=True):
        change = (score >= 0.5) != (base >= 0.5)
        rec = booking3_eval.summary(y[i], g[i], fold[i], base, score)
        v = r[name] = {k: rec[k] for k in ("correct", "net", "by_fold", "log_gain", "fixed", "harmed")}
        v.update(
            interval=rec["orders"]["interval"],
            rescued=int(np.sum(wrong & change)),
            lost=int(np.sum(right & change)),
        )
        print(key, name, v, flush=True)
    return r


def run():
    x, y, g, ids = booking3.load_manifest()
    panels = {k: compare(k, x, y, g, ids) for k in KEYS}
    report = dict(
        protocol="5c112688",
        scope="No positive spending, assigned to Earth by the frozen routing rule.",
        limits="Age frequencies and development errors were previously inspected. Only query ages change. Common errors are measured after predicting.",
        panels=panels,
    )
    (REPORT / "age_queries.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--fit", choices=KEYS)
    args = cli.parse_args()
    with threadpool_limits(3 if args.fit else 1):
        if args.fit:
            worker(args.fit)
        else:
            run()
