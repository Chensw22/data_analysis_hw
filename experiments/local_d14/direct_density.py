"""Give three payer models direct local density contrasts with no auxiliary targets."""

import argparse
import hashlib
import json
import resource
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.local_d14 import age_queries, bill_ratios, bill_registration, booking3, joint_prices
from experiments.local_d14.roster_contrasts import CACHE, FEES, REPORT, profiles, sha256

OUT = CACHE / "density_77d0f516"
equal = np.testing.assert_array_equal


def fields(x, g, cell, bump=0.0):
    fees = x[FEES].to_numpy(float)
    feat = np.full((len(g), 4), np.nan)
    for j, (peak, side) in enumerate([(0.0221, 0.11495), (0.0939, 0.0078)]):
        group = cell < 2 if j == 0 else cell == 2
        ok = group & np.isfinite(fees).all(1)
        amount, _ = joint_prices.amounts(fees, joint_prices.missing_share.ALPHA[j], True)
        peak += bump
        coords = [a + b for a in (-peak, 0.0, peak) for b in (0.0, -side, side)]
        counts = bill_ratios.counts(g, amount, ok, coords)[:, ok].reshape(3, 3, -1)

        def diffs(c):
            low, same, high = np.log1p(c)
            return np.c_[low - same, low - high]

        feat[ok] = np.c_[diffs(counts[:, 0]), diffs(counts[:, 1:].sum(1))]
    return feat


def inputs():
    x, y, g, ids = booking3.load_manifest()
    assert "Transported" not in x and x.shape[1] == 15
    cell = profiles(x, g)[0]
    tables = []
    digest = hashlib.sha256()
    for offset in (0.0, 0.01):
        z = fields(x, g, cell, offset)
        digest.update(z.astype("<f8").tobytes())
        tab = x.copy()
        tab[["primary", "primary_sides", "flank", "flank_sides"]] = z
        tables.append(tab)
    return x, y, g, ids, cell, tables, digest.hexdigest()


def specs(key, fold, y, g, ids, cell, digest):
    a, b = age_queries.indices(key, g, len(y), fold)
    assert a.max() < len(y) and not np.intersect1d(g[a], g[b]).size
    t, q = a[cell[a] < 3], b[cell[b] < 3]
    return dict(t=t, q=q, ids=ids[q], seed=441, weight=booking3.WEIGHT, labels=y[t], digest=digest)


def control(key, k, spec, cell):
    path = bill_registration.OUT / f"{key}{k}.npz"
    with np.load(path) as z:
        t, q = z["t"], z["q"]
        left, right = cell[t] < 3, cell[q] < 3
        for name, x in dict(
            t=t[left],
            q=q[right],
            ids=z["ids"][right],
            seed=z["seed"],
            weight=z["weights"],
            labels=z["labels"][left],
        ).items():
            equal(x, spec[name])
        return z["pred"][0, right]


def worker(key):
    import torch

    sys.path.insert(0, str(booking3.SOURCE / "packages"))
    from causilo.v1_5.execution import memory

    torch.set_num_threads(3)
    memory.EXECUTION_MEMORY_FRACTION = 0.12
    assert sha256(booking3.SOURCE / "model.safetensors") == booking3.WEIGHT
    x, y, g, ids, cell, tables, digest = inputs()
    OUT.mkdir(exist_ok=True)
    start = time.monotonic()
    for k in range(3 if key == "new" else 4):
        spec = specs(key, k, y, g, ids, cell, digest)
        path = OUT / f"{key}{k}.npz"
        if path.exists():
            with np.load(path) as z:
                for field, value in spec.items():
                    equal(z[field], value)
            continue
        t, q = spec["t"], spec["q"]
        pred = np.full((3, len(q)), np.nan)
        if key != "block":
            pred[0] = control(key, k, spec, cell)
        for r, tab in enumerate([x, *tables]):
            if r == 0 and key != "block" and k != 0:
                continue
            for j in range(3):
                a = t[cell[t] == j]
                b = np.flatnonzero(cell[q] == j)
                v = booking3.forecast(tab.iloc[a], y[a], tab.iloc[q[b]], 441)[:, 1]
                if r == 0 and key != "block":
                    np.testing.assert_allclose(v, pred[0, b], atol=1e-5, rtol=0)
                    equal(v >= 0.5, pred[0, b] >= 0.5)
                pred[r, b] = v
        assert np.all((pred > 0) & (pred < 1))
        peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
        np.savez_compressed(path, **spec, pred=pred, peak=peak)
        print(key, k, len(q), peak, "MiB", round(time.monotonic() - start, 1), "s", flush=True)


def price_adjustment(key, x, y, g, ids, f, p):
    from experiments.local_d14 import reselect_late as rules
    from experiments.local_d14.roster_contrasts import odds
    from scipy.special import expit

    library = rules.library(x, g)
    prices = {k: library[k] for k in ("mars", "personal", "food", "outer", "route", "food_density")}
    _, _, before, after, _ = rules.reading(key, x, y, g, ids)
    equal(p, after)
    out = np.full(len(y), np.nan)
    for h, (t, q, teacher) in enumerate(rules.signed_tariff.teachers(key, x, y, g, ids, f)):
        equal(t, np.flatnonzero(f != h))
        equal(q, np.flatnonzero(f == h))
        total = rules.adjustments(x, g, ids, library, t, y[t], teacher, q)[0][0]
        np.testing.assert_allclose(expit(odds(before[q]) + total), p[q], atol=1.0e-11, rtol=0)
        out[q] = rules.adjustments(x, g, ids, prices, t, y[t], teacher, q)[0][0]
    assert np.isfinite(out).all()
    return out


def panel(key, args):
    x, y, g, ids, cell, _, digest = args
    f, p, _ = joint_prices.late_transfer.inputs(key, ids, g, len(y))
    rows = np.flatnonzero(cell[: len(y)] < 3)
    v = np.full((3, len(y)), np.nan)
    peaks = []
    for k in np.unique(f):
        spec = specs(key, k, y, g, ids, cell, digest)
        q = spec["q"]
        equal(q, rows[f[rows] == k])
        with np.load(OUT / f"{key}{k}.npz") as z:
            for field, value in spec.items():
                equal(z[field], value)
            v[:, q] = z["pred"]
            peaks.append(int(z["peak"]))
            if key != "block":
                raw = control(key, k, spec, cell)
                equal(v[0, q] >= 0.5, raw >= 0.5)
                np.testing.assert_allclose(v[0, q], raw, atol=1e-5, rtol=0)
    assert np.isfinite(v[:, rows]).all()
    raw, main, shifted = v[:, rows]
    parent = p[rows]

    def audit(b, a):
        z = joint_prices.booking3_eval.summary(y[rows], g[rows], f[rows], b, a)
        return {k: z[k] for k in ("fixed", "harmed", "correct", "net", "log_gain", "by_fold")} | dict(
            interval=z["orders"]["interval"]
        )

    metrics = dict(
        raw=audit(raw, main),
        placebo=audit(shifted, main),
        direct=audit(parent, main),
        half=audit(parent, 0.5 * (main + parent)),
        half_raw=audit(parent, 0.5 * (raw + parent)),
        half_shifted=audit(parent, 0.5 * (shifted + parent)),
    )
    from scipy.special import expit
    from experiments.local_d14.roster_contrasts import odds

    cost = price_adjustment(key, x, y, g, ids, f, p)
    assert not cost[cell[: len(y)] >= 3].any()
    d = odds(main) - odds(raw) - cost[rows]
    alt = odds(shifted) - odds(raw) - cost[rows]
    for name, shift in (
        ("replace_half", 0.5 * d),
        ("replace", d),
        ("replace_shifted_half", 0.5 * alt),
        ("remove_half", -0.5 * cost[rows]),
        ("remove", -cost[rows]),
    ):
        metrics[name] = audit(parent, expit(odds(parent) + shift))
    print(key, [(k, z["net"], z["log_gain"]) for k, z in metrics.items()], flush=True)
    checks = {}
    for label, vector in [
        ("main_minus_shifted", odds(main) - odds(shifted)),
        ("main_minus_raw", odds(main) - odds(raw)),
        ("shifted_minus_raw", odds(shifted) - odds(raw)),
    ]:
        checks[label] = {}
        for model, b in (("raw", raw), ("local", parent)):
            r = audit(b, expit(odds(b) + 0.5 * vector))
            r["gradient"] = float(vector @ (y[rows] - b))
            checks[label][model] = r
        print(
            key,
            label,
            [(r["net"], round(r["gradient"], 2), r["log_gain"]) for r in checks[label].values()],
            flush=True,
        )
    return dict(rows=len(rows), peak_mib=max(peaks), metrics=metrics, checks=checks)


def run():
    args = inputs()
    panels = {k: panel(k, args) for k in ("aligned", "new")}
    advance = all(
        v["metrics"][k][m] > 0
        for v in panels.values()
        for k in ("raw", "placebo")
        for m in ("net", "log_gain")
    )
    if advance:
        if not (OUT / "block3.npz").exists():
            print("Run --fit block for held intervals", flush=True)
            return
        panels["block"] = panel("block", args)
    result = dict(
        protocol="77d0f516",
        replacement_protocol="4e3b72e5",
        diagnostic_protocol="5c52122a",
        digest=args[-1],
        panels=panels,
        block_required=advance,
        limits="Held-out whole orders. Unlabeled matches can use complete public roster. Same labels used earlier for method development.",
    )
    (REPORT / "direct_density.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--fit", choices=age_queries.KEYS)
    a = cli.parse_args()
    with threadpool_limits(3 if a.fit else 1):
        if a.fit:
            worker(a.fit)
        else:
            run()
