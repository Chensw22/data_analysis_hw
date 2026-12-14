"""Compare identical regional classifiers with and without age/route price alignment."""

import argparse
import hashlib
import json
import resource
import sys
import time
import numpy as np
from scipy.special import logit, expit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import age_queries, aligned_prices as ap, booking3, late_transfer, sleep_propensity
from experiments.local_d14.roster_contrasts import CACHE, REPORT, profiles, sha256

OUT = CACHE / "aligned_65826658"
PANELS = ("aligned", "new", "block")
ADDITIONAL = ("third", "repeat", "macro")
ARMS = ("half", "full", "average")
equal = np.testing.assert_array_equal


def tables(x, g):
    z = np.full((2, len(g), 4), np.nan)
    for h, i, L, w, a, r, _ in ap.inputs(x, g):
        for k, v in enumerate((L, L - ap.AGE[h, a] - ap.ROUTE[h, r])):
            for m, d in enumerate((-ap.PEAK[h], 0, ap.PEAK[h])):
                u, _, mass = ap.neighbors(g[i], v, w, d)
                z[k, i, m] = np.log1p(np.bincount(u, weights=mass, minlength=len(i)))
            z[k, i, 3] = z[k, i, 0] - z[k, i, 1]
    equal(np.isnan(z[0]), np.isnan(z[1]))
    tab = []
    for row in z:
        tmp = x.copy()
        tmp[["low", "same", "high", "low_same"]] = row
        tab.append(tmp)
    return tab, hashlib.sha256(z.astype("<f8").tobytes()).hexdigest(), np.isfinite(z[0, :, 0])


def specs(key, k, y, g, ids, cell, digest):
    if key in ADDITIONAL:
        t, q = booking3.split(g, len(y), k, repeat=key == "repeat", macro=key == "macro")
    else:
        t, q = age_queries.indices(key, g, len(y), k)
    assert not np.intersect1d(g[t], g[q]).size
    t, q = t[cell[t] < 4], q[cell[q] < 4]
    return dict(t=t, q=q, ids=ids[q], train=y[t], seed=441, digest=digest, checkpoint=booking3.WEIGHT)


def worker(key):
    import torch

    sys.path.insert(0, str(booking3.SOURCE / "packages"))
    from causilo.v1_5.execution import memory

    torch.set_num_threads(3)
    memory.EXECUTION_MEMORY_FRACTION = 0.12
    assert sha256(booking3.SOURCE / "model.safetensors") == booking3.WEIGHT
    x, y, g, ids = booking3.load_manifest()
    cell = profiles(x, g)[0]
    variants, digest, _ = tables(x, g)
    OUT.mkdir(exist_ok=True)
    start = time.monotonic()
    for k in range(4 if key in ("aligned", "block") else 3):
        spec = specs(key, k, y, g, ids, cell, digest)
        path = OUT / f"{key}{k}.npz"
        if path.exists():
            with np.load(path) as z:
                for field, v in spec.items():
                    equal(z[field], v)
            continue
        t, q = spec["t"], spec["q"]
        scores = np.full((2, len(q)), np.nan)
        for j in range(4):
            a = t[cell[t] == j]
            b = np.flatnonzero(cell[q] == j)
            for r, tab in enumerate(variants):
                scores[r, b] = booking3.forecast(tab.iloc[a], y[a], tab.iloc[q[b]], 441)[:, 1]
        assert ((scores > 0) & (scores < 1)).all()
        peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
        np.savez_compressed(path, **spec, scores=scores, peak=peak)
        print(key, k, len(q), peak, "MiB", round(time.monotonic() - start, 1), "s", flush=True)


def evaluate():
    x, y, g, ids = booking3.load_manifest()
    cell = profiles(x, g)[0]
    _, digest, ok = tables(x, g)
    i = np.flatnonzero(cell[: len(y)] < 4)
    eligible = ok[: len(y)]
    fits = []
    effects = []
    peak = 0
    diag = {}
    for key in PANELS:
        f, p, _ = late_transfer.inputs(key, ids, g, len(y))
        scores = np.full((2, len(y)), np.nan)
        for k in np.unique(f):
            spec = specs(key, int(k), y, g, ids, cell, digest)
            q = spec["q"]
            equal(q, i[f[i] == k])
            with np.load(OUT / f"{key}{k}.npz") as z:
                for field, v in spec.items():
                    equal(z[field], v)
                peak = max(peak, int(z["peak"]))
                scores[:, q] = z["scores"]
        assert np.isfinite(scores[:, i]).all()
        fits.append((scores[0, i], scores[1:, i]))
        v = np.tile(p, (len(ARMS), 1))
        a, b = scores[:, eligible]
        d = logit(b) - logit(a)
        v[0, eligible] = expit(logit(p[eligible]) + 0.5 * d)
        v[1, eligible] = expit(logit(p[eligible]) + d)
        v[2, eligible] = 0.5 * (p[eligible] + b)
        effects.append((p, v))

        def metrics(b, r):
            net = int(((r >= 0.5) == y).sum() - ((b >= 0.5) == y).sum())
            ll = float(np.log(np.where(y, r / b, (1 - r) / (1 - b))).sum())
            return [net, round(ll, 5)]

        diag[key] = {}
        for j in range(4):
            use = cell[: len(y)] == j
            before, after = np.where(use, scores, p)
            diag[key][str(j)] = dict(native=metrics(before, after), half=metrics(p, np.where(use, v[0], p)))
    native, _ = sleep_propensity.assess(y[i], g[i], fits, ("aligned",))
    results, ok = sleep_propensity.assess(y, g, effects, ARMS)
    main = results["half"]
    net = np.subtract(main["fixed"], main["harmed"])
    advance = ok and bool(np.all(net > 0) and min(main["by_split_log_gain"]) > 0)
    print("net", net, "ll", main["by_split_log_gain"], "peak", peak, flush=True)
    report = dict(
        protocol="65826658",
        digest=digest,
        panels=PANELS,
        order=["mean", "lower", "upper"],
        payers=len(i),
        eligible=int(eligible.sum()),
        native=native,
        results=results,
        by_cell=diag,
        advance=advance,
        peak_mib=peak,
        limits="Paired single-member fits. The three panels reuse outcomes and earlier feature discoveries.",
    )
    (REPORT / "aligned_regional.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", choices=PANELS + ADDITIONAL)
    args = parser.parse_args()
    with threadpool_limits(1):
        if args.fit:
            worker(args.fit)
        else:
            evaluate()
