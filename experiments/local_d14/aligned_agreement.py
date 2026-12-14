"""Two independent fits on common aligned amounts, conditioned on a retained base decision."""

import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import (
    aligned_regional as ar,
    booking3,
    extra_transfer as extra,
    price_anchors as pa,
    sleep_propensity,
)
from experiments.local_d14.roster_contrasts import REPORT, profiles

ARMS = ("main", "unaligned", "regional", "anchor", "local")
GROUPS = ("up", "down", "Earth", "Mars", "Europa", "relaxed", "other")
equal = np.testing.assert_array_equal


def prices(fields, g, t, q, labels, n):
    assert len(t) == len(labels) and not np.intersect1d(g[t], g[q]).size
    out = np.full((2, n), np.nan)
    for field in fields.values():
        i = field[0]
        a = np.flatnonzero(np.isin(i, t))
        b = np.flatnonzero(np.isin(i, q))
        at = np.searchsorted(t, i[a])
        equal(t[at], i[a])
        val, _ = pa.forecast(field, a, b, labels[at])
        out[:, i[b]] = expit(val[[1, 4]])
    return out


def decide(base, locked, raw, food, regional, price):
    ref = base >= 0.5
    assert np.isfinite(raw).all()
    eligible = ~locked & ((np.array(raw) >= 0.5) == ref).all(0) & np.isfinite(price[0])
    assert np.isfinite(regional[:, eligible]).all() and np.isfinite(price[:, eligible]).all()

    def apply(*values):
        a = np.array([food, *values])
        switch = eligible & ((a >= 0.5) != ref).all(0)
        return np.where(switch, a.mean(0), base)

    return np.stack(
        [
            apply(regional[1], price[0]),
            apply(regional[0], price[1]),
            apply(regional[1]),
            apply(price[0]),
            apply(),
        ]
    )


def groups(base, main, cell, relaxed):
    other = (base >= 0.5) != (relaxed >= 0.5)
    mask = [base < 0.5, base >= 0.5, cell < 2, cell == 2, cell == 3, other, ~other]
    return np.where(mask, main, base)


def run():
    x, y, g, ids = booking3.load_manifest()
    n = len(y)
    cell = profiles(x, g)[0]
    digest = ar.tables(x, g)[1]
    fields = dict(pa.inputs(x, g))
    parts = []
    detail = []
    for key in ar.PANELS:
        fold, raw, stages, refs = extra.source(key, x, y, g, ids)
        inner = extra.refits(None, key, x, y, g, ids, fold, raw)
        base, alt = extra.decisions(fold, stages, inner, refs["ranked"])
        locked = (base >= 0.5) != (refs["ranked"] >= 0.5)
        reg = np.full((2, n), np.nan)
        price = np.full((2, n), np.nan)
        for k in np.unique(fold):
            t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            spec = ar.specs(key, k, y, g, ids, cell, digest)
            equal(spec["q"], q[cell[q] < 4])
            equal(spec["t"], t[cell[t] < 4])
            with np.load(ar.OUT / f"{key}{k}.npz") as z:
                for field, value in spec.items():
                    equal(z[field], value)
                reg[:, spec["q"]] = z["scores"]
            price[:, q] = prices(fields, g, t, q, y[t], n)[:, q]
        main = decide(base, locked, [raw[0], raw[1], refs["ranked"]], stages[-1], reg, price)
        parts.append((base, main))
        detail.append((base, groups(base, main[0], cell[:n], alt["relaxed"]["main"])))
    result, ok = sleep_propensity.assess(y, g, parts, ARMS)
    rows, _ = sleep_propensity.assess(y, g, detail, GROUPS)
    scores = result["main"]
    net = np.subtract(scores["fixed"], scores["harmed"])
    advance = bool(ok and np.all(net > 0) and min(scores["by_split_log_gain"]) > 0)
    print(net, scores["by_split_log_gain"], advance)
    report = dict(
        protocol="f7c35d79",
        panels=ar.PANELS,
        order=["mean", "lower", "upper"],
        main=result,
        subsets=rows,
        advance=advance,
        limits="Models use shared bills and earlier selected offsets, and reuse outcomes across splits. Replaying the previous decision gate does not reproduce the historical classifier.",
    )
    (REPORT / "aligned_agreement.json").write_text(json.dumps(report, indent=2) + "\n")


def check_test():
    import pandas as pd
    from experiments.local_d14.roster_contrasts import ART, CACHE
    from experiments.local_d14 import late_stable

    x, y, g, ids = booking3.load_manifest()
    n = len(y)
    names, b = late_stable.scored()
    equal(names, ids[n:])
    cell = profiles(x, g)[0][n:]
    with np.load(ar.OUT / "test.npz") as z:
        for key, value in dict(
            ids=ids, labels=y, digest=ar.tables(x, g)[1], checkpoint=booking3.WEIGHT, seed=441
        ).items():
            equal(z[key], value)
        reg = z["scores"]
        peak = int(z["peak"])
    f, raw, stages, refs = extra.source("test", x, y, g, ids)
    inner = extra.refits(None, "test", x, y, g, ids, f, raw)
    best, alt = extra.decisions(f, stages, inner, refs["official"])
    equal(best >= 0.5, b >= 0.5)
    locked = (refs["official"] >= 0.5) != (b >= 0.5)
    assert locked.sum() == 24
    with np.load(CACHE / "aligned.npz") as z:
        equal(z["ids"], ids)
        paid = z["paid"][n:]
    blend = (raw[0] + raw[1]) / 2
    np.testing.assert_allclose(paid, np.where(cell < 2, (blend + raw[2]) / 2, blend), atol=1e-12, rtol=0)
    fields = dict(pa.inputs(x, g))
    price = prices(fields, g, np.arange(n), np.arange(n, len(ids)), y, len(g))[:, n:]
    scores = decide(b, locked, [raw[0], raw[1], paid], stages[-1], reg, price)
    picks = (scores >= 0.5) != (b >= 0.5)
    primary = picks[0]
    equal(scores[0, locked], b[locked])
    matches = (inner[:, 2, primary] >= 0.5) == (scores[0, primary] >= 0.5)
    subsets = groups(b, scores[0], cell, alt["relaxed"]["main"])
    sizes = ((subsets >= 0.5) != (b >= 0.5)).sum(1)
    overlap = {}
    for path in sorted((REPORT.parent / "online_iteration_d14" / "attempts").glob("*.json")):
        tab = pd.read_csv(ART / path.stem / "submission.csv")
        equal(tab.PassengerId, names)
        other = tab.Transported.to_numpy()
        conflict = other != (b >= 0.5)
        overlap[path.stem] = int((primary & conflict).sum())
    counts = {}
    for j, name in enumerate(ARMS):
        counts[name] = int(picks[j].sum())
    flags = [raw[0], raw[1], paid, reg[1], price[0], stages[-1]]
    active = (np.vstack(flags) >= 0.5) == (b >= 0.5)
    equal(primary, ~locked & np.isfinite(price[0]) & active[:3].all(0) & (~active[3:]).all(0))
    info = dict(
        protocol="f7c35d79",
        changes=counts,
        subsets=dict(zip(GROUPS, sizes.tolist(), strict=True)),
        peak_mib=peak,
        ids=names[primary].tolist(),
        up=(scores[0, primary] >= 0.5).tolist(),
        other_trials=overlap,
        refits=matches.sum(0).tolist(),
        same_without_alignment=int((picks[1] & primary).sum()),
        support_mean=scores[0, primary].round(4).tolist(),
    )
    print(info)
    (REPORT / "aligned_agreement_test.json").write_text(json.dumps(info, indent=2) + "\n")
    return names, b, scores[0]


def fit_test():
    import resource
    import sys
    import torch

    assert json.loads((REPORT / "aligned_agreement.json").read_text())["advance"]
    sys.path.insert(0, str(booking3.SOURCE / "packages"))
    from causilo.v1_5.execution import memory

    torch.set_num_threads(3)
    memory.EXECUTION_MEMORY_FRACTION = 0.12
    assert ar.sha256(booking3.SOURCE / "model.safetensors") == booking3.WEIGHT
    x, y, g, ids = booking3.load_manifest()
    assert not np.intersect1d(g[: len(y)], g[len(y) :]).size
    cell = profiles(x, g)[0]
    variants, digest, _ = ar.tables(x, g)
    scores = np.full((2, len(ids) - len(y)), np.nan)
    for j in range(4):
        t = np.flatnonzero(cell[: len(y)] == j)
        q = np.flatnonzero(cell[len(y) :] == j)
        for k, tab in enumerate(variants):
            scores[k, q] = booking3.forecast(tab.iloc[t], y[t], tab.iloc[len(y) + q], 441)[:, 1]
        print(j, len(t), len(q), flush=True)
    equal(np.isfinite(scores).all(0), cell[len(y) :] < 4)
    peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    np.savez_compressed(
        ar.OUT / "test.npz",
        ids=ids,
        labels=y,
        digest=digest,
        peak=peak,
        checkpoint=booking3.WEIGHT,
        seed=441,
        scores=scores,
    )
    print(peak, "MiB")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-test", action="store_true")
    parser.add_argument("--check-test", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(1):
        if args.check_test:
            check_test()
        elif args.fit_test:
            fit_test()
        else:
            run()
