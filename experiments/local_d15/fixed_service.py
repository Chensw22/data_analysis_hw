"""Average over integer bills that preserve total spending and the fixed service contrast."""

import json
import resource
import sys
import time
import numpy as np
import pandas as pd
from scipy.special import betaincinv, expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15.service_contrast import b, tw, COEF, FEES

PROTOCOL = "b78c1300"
OUT = tw.OUT.parent / PROTOCOL
NAMES = ("constrained", "within_pairs", "half", "probability")
POINTS = 16
equal = np.testing.assert_array_equal


def bills(fee):
    equal(fee, fee.astype(int))
    u = (np.arange(POINTS) + 0.5) / POINTS
    A = betaincinv(0.1, 0.1, u)
    B = A[(np.arange(POINTS) * 7) % POINTS]
    U = u[(np.arange(POINTS) * 5) % POINTS]
    room, food, shop, spa, vr = fee.astype(int).T
    one, two = food + shop, spa + vr
    adjustment = np.zeros((2, len(fee), POINTS), int)
    for i, (r, a, c) in enumerate(zip(room, one, two, strict=True)):
        k = np.arange(-(r // 12), min(a // 5, c // 7) + 1)
        mass = np.ones(len(k))
        for v, alpha in ((r + 12 * k, 0.1), (a - 5 * k, 0.2), (c - 7 * k, 0.2)):
            mass *= (v + 1) ** alpha - v**alpha
        assert mass.min() > 0
        cdf = mass.cumsum()
        adjustment[0, i] = k[np.searchsorted(cdf, U * cdf[-1])]
    first = one[:, None] - 5 * adjustment
    last = two[:, None] - 7 * adjustment
    shopping = np.rint(first * A).astype(int)
    care = np.rint(last * B).astype(int)
    result = np.stack(
        [room[:, None] + 12 * adjustment, shopping, first - shopping, care, last - care], axis=-1
    )
    assert (result >= 0).all()
    for coef in (np.ones(5, int), np.array(COEF)):
        equal(result @ coef, np.broadcast_to((fee @ coef)[:, None], result.shape[:-1]))
    return result


def roster(x, g, n):
    assert "Transported" not in x
    cell, frame = b.profiles(x, g)
    fee = x[FEES].to_numpy(float)
    ok = (cell < 2) & np.isfinite(fee.sum(1)) & x.HomePlanet.eq("Earth").fillna(False).to_numpy(bool)
    equal([ok[:n].sum(), ok[n:].sum()], [2561, 1255])
    return cell, frame, np.flatnonzero(ok[:n])


def variants(x, g, i, base):
    fee = x[FEES].to_numpy(float)[i]
    draws = bills(fee)
    changed = [c for c in base if c.startswith(("shop_", "personal_"))]
    same = base.columns.difference(changed)
    # Deduplicate repeats only for an identical passenger and all five amounts.
    key = np.column_stack((np.broadcast_to(i[:, None], draws.shape[:-1]).ravel(), draws.reshape(-1, 5)))
    _, pos, rev = np.unique(key, axis=0, return_index=True, return_inverse=True)
    first = np.unravel_index(pos, draws.shape[:-1])
    original = b.profiles(x, g)[0]
    slices = []
    for h in range(2):
        for m in range(POINTS):
            a = np.flatnonzero((first[0] == h) & (first[2] == m))
            if len(a) == 0:
                continue
            j = first[1][a]
            copy = x.copy()
            copy.loc[i[j], FEES] = draws[h, j, m].astype(float)
            other, raw = b.profiles(copy, g)
            equal(other, original)
            assert base[same].equals(raw[same])
            table = raw.iloc[i[j]].copy()
            table.index = a
            slices.append(table)
    lookup = pd.concat(slices).sort_index()
    equal(lookup.index, np.arange(len(pos)))
    equal(key[pos][rev.ravel()], key)
    return lookup, rev.reshape(draws.shape[:-1]), key[pos, 0]


def fold_data(count, k, f, ids, y, g, cell):
    source = tw.OUT if count == 12 else tw.sixfold.OUT
    t = np.flatnonzero(f != k)
    q = np.flatnonzero((f == k) & (cell[: len(y)] < 2))
    assert not np.intersect1d(g[t], g[q]).size
    with np.load(source / f"{k}_0.npz") as z:
        for key, value in dict(t=t, q=q, ids=ids[q], labels=y[t], seed=0, weights=b.WEIGHT).items():
            equal(z[key], value)
        return t, q, z["p"]


def fit():
    import torch

    sys.path.insert(0, str(b.SOURCE / "packages"))
    from causilo.v1_5.execution import memory

    memory.EXECUTION_MEMORY_FRACTION = 0.12
    torch.set_num_threads(3)
    assert b.sha256(b.SOURCE / "model.safetensors") == b.WEIGHT
    x, y, g, ids = b.load_manifest()
    cell, base, i = roster(x, g, len(y))
    start = time.monotonic()
    alt, rev, rows = variants(x, g, i, base)
    print("distinct queries", len(rows), flush=True)
    OUT.mkdir(exist_ok=True)
    for count in (6, 12):
        f = tw.folds(g, len(y)) % count
        for k in range(count):
            path = OUT / f"{count}_{k}.npz"
            if path.exists():
                continue
            t, q, ref = fold_data(count, k, f, ids, y, g, cell)
            which = np.flatnonzero(f[i] == k)
            ask = rev[:, which]
            scores = np.full(len(rows), np.nan)
            err = []
            for c in (0, 1):
                train = t[cell[t] == c]
                a = cell[q] == c
                j = np.flatnonzero((f[rows] == k) & (cell[rows] == c))
                query = pd.concat([base.iloc[q[a]], alt.iloc[j]], ignore_index=True)
                p = b.forecast(base.iloc[train], y[train], query, b.SEEDS[0])[:, 1]
                old = p[: a.sum()]
                err.append(float(np.max(abs(old - ref[a]))))
                np.testing.assert_allclose(old, ref[a], atol=5e-5, rtol=0)
                equal(old >= 0.5, ref[a] >= 0.5)
                scores[j] = p[a.sum() :]
            equal(np.isfinite(scores), f[rows] == k)
            z = scores[ask]
            assert ((z > 0) & (z < 1)).all()
            pred = np.vstack((expit(logit(z).mean(2)), z[0].mean(1)))
            peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                t=t,
                idx=i[which],
                ids=ids[i[which]],
                pred=pred,
                err=err,
                peak=peak,
                queries=np.isfinite(scores).sum(),
                controls=len(ref),
                protocol=PROTOCOL,
                weights=b.WEIGHT,
            )
            tmp.replace(path)
            print(
                count,
                k,
                np.isfinite(scores).sum(),
                peak,
                max(err),
                round(time.monotonic() - start, 1),
                flush=True,
            )


def read_predictions(count, f, cell, ids, y, g, i):
    check = []
    baseline = np.full(len(y), np.nan)
    values = np.full((3, len(y)), np.nan)
    for k in range(count):
        path = OUT / f"{count}_{k}.npz"
        t, q, ref = fold_data(count, k, f, ids, y, g, cell)
        baseline[q] = ref
        h = i[f[i] == k]
        with np.load(path) as z:
            for key, value in dict(
                t=t, idx=h, ids=ids[h], protocol=PROTOCOL, weights=b.WEIGHT, controls=len(q)
            ).items():
                equal(z[key], value)
            values[:, h] = z["pred"]
            check.append(
                dict(
                    sha256=b.sha256(path),
                    peak=float(z["peak"]),
                    maximum_error=float(z["err"].max()),
                    queries=int(z["queries"]),
                    controls=int(z["controls"]),
                )
            )
    equal(np.where(np.isfinite(values).all(0))[0], i)
    equal(np.isfinite(baseline), cell[: len(y)] < 2)
    assert sum(r["queries"] for r in check) == 48226
    return (
        baseline,
        np.stack([values[0, i], values[1, i], 0.5 * (values[0, i] + baseline[i]), values[2, i]]),
        check,
    )


def panel(args, f, ref, count):
    from experiments.local_d15 import support_scale as ss

    x, y, g, ids, cell, i = args
    original, arms, checks = read_predictions(count, f, cell, ids, y, g, i)
    raw_pred = original[i]
    assert ((arms > 0) & (arms < 1)).all()
    source = tw.OUT if count == 12 else tw.sixfold.OUT
    with np.load(source / "replay.npz") as z:
        equal(z["fold"], f)
        equal(z["ids"], ids[: len(y)])
        before = z["ranked"]
        food = z["food_density"]
        fixed = z["blend"]
        if count == 12:
            raw, price, shift, bills = z["bases"], z["price"], z["shift"], z["bill_estimate"]
        else:
            raw, price = z["bases"][1], z["price"][1]
            shift, bills = ss.extras(x, y, g, ids, f)
    equal(raw[2], original)
    np.testing.assert_allclose((fixed[i] + raw_pred) / 2, before[i], atol=1e-12, rtol=0)
    old = ss.assemble(dict(ranked=before, food_density=food), raw, price, shift, bills)[-1]
    np.testing.assert_allclose(old, ref, atol=1.0e-10, rtol=0)
    equal(old >= 0.5, ref >= 0.5)
    after = []
    for a in arms:
        ranked = before.copy()
        ranked[i] = 0.5 * (fixed[i] + a)
        updated = food.copy()
        updated[i] = expit(logit(ranked[i]) + logit(food[i]) - logit(before[i]))
        assembled = ss.assemble(dict(ranked=ranked, food_density=updated), raw, price, shift, bills)[-1]
        # Independently compute changed predictions on the odds scale.
        odds = (
            (ranked[i] / (1 - ranked[i]))
            * ((1 - before[i]) / before[i])
            * (food[i] / (1 - food[i]))
            * np.exp(shift[i])
        )
        directly = odds / (1 + odds)
        allow = (raw[0, i] < 0.5) & (raw[1, i] < 0.5) & (ranked[i] < 0.5) & (odds < 1) & np.isfinite(price[i])
        directly[allow] = price[i[allow]]
        answer = ref.copy()
        answer[i] = np.where(np.isfinite(bills[i]), 0.75 * directly + 0.25 * bills[i], directly)
        np.testing.assert_allclose(answer, assembled, atol=1e-10, rtol=0)
        equal(answer >= 0.5, assembled >= 0.5)
        after.append(answer)
    return (raw_pred, arms), (ref, np.stack(after)), checks


def run():
    from experiments.local_d15 import adjacent_covariance as ac

    x, y, g, ids = b.load_manifest()
    cell, _, i = roster(x, g, len(y))
    f, final, _, hashes = ac.sc.inputs(y, g, ids)
    data = (x, y, g, ids, cell, i)
    native = []
    combined = []
    details = {}
    for count, ref in zip((6, 12), final[1:], strict=True):
        a, z, details[count] = panel(data, f % count, ref, count)
        native.append(a)
        combined.append(z)
    stats, _ = ac.cv.up.sleep_propensity.assess(y[i], g[i], native, NAMES)
    effects, ok = ac.ct.summarize(y, g, final, combined, cell[: len(y)] < 4, NAMES)
    support = ac.unanimous(y, g, ids, f, combined, NAMES)
    key = NAMES[0]
    net = np.subtract(stats[key]["fixed"], stats[key]["harmed"])
    common = np.subtract(support[key]["repaired"], support[key]["broken"])
    passed = ok and min(net) > 0 and min(stats[key]["by_split_log_gain"]) > 0 and min(common) > 0
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        controls=details,
        seed=b.SEEDS[0],
        weight=b.WEIGHT,
        contrast=COEF,
        points=POINTS,
        eligible=len(i),
        native=stats,
        combined=effects,
        consensus=support,
        advance=bool(passed),
        limits="A constrained integer approximation, using a service contrast developed on these data. Only query amounts inside the Earth branch change. Later log-odds shifts stay fixed. These are not new independent test results.",
    )
    (ac.cv.REPORT / "fixed_service.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("regional", net, "combined", effects[key]["net_by_split"], "consensus", support[key], passed)


if __name__ == "__main__":
    with threadpool_limits(3 if "--fit" in sys.argv else 1):
        fit() if "--fit" in sys.argv else run()
