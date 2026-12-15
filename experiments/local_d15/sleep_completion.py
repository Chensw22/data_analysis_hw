"""Isolate completion of sleep and the corresponding change to peer counts."""

import json
import resource
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import nonpayer_context as nc
from experiments.local_d15.linear_location import FEES, cv

PROTOCOL = "55d67245"
PANELS = ("sixfold", "twelvefold")
NAMES = ("completed", "own_only", "direct", "affected_orders")
NATIVE = ("completed", "own_only")


def designs(x, g, ids, n):
    cell, (_, _, original) = nc.inputs(x, g, ids)
    fees = x[FEES].to_numpy(float)
    eligible = (cell == 4) & x.Age.ge(13).fillna(False).to_numpy(bool) & (fees == 0).all(1)
    missing = x.CryoSleep.isna().to_numpy()
    known = eligible & ~missing
    asleep = x.CryoSleep.eq("True").fillna(False).to_numpy(bool)
    cv.equal([known.sum(), asleep[known].sum()], [1488, 1469])
    fill = eligible & missing
    rows = np.flatnonzero(cell[:n] == 4)
    involved = (cell == 4) & np.isin(g, g[fill])
    own = original.copy()
    own.loc[fill, "CryoSleep"] = "True"
    both = own.copy()
    now = asleep | fill
    both["sleeping_peers"] = np.bincount(g, weights=now)[g] - now
    increment = np.bincount(g, weights=fill)[g] - fill
    cv.equal(both.sleeping_peers.to_numpy() - original.sleeping_peers.to_numpy(), increment)
    assert original.drop(columns=["CryoSleep", "sleeping_peers"]).equals(
        both.drop(columns=["CryoSleep", "sleeping_peers"])
    )
    assert own.drop(columns="CryoSleep").equals(original.drop(columns="CryoSleep"))
    cv.equal(own.CryoSleep.eq("True").fillna(False).to_numpy(bool), now)
    coverage = {
        key: [int(mask[:n].sum()), int(mask[n:].sum())]
        for key, mask in [
            ("nonpayer", cell == 4),
            ("observed", known),
            ("asleep", known & asleep),
            ("filled", fill),
            ("involved", involved),
        ]
    }
    cv.equal(list(coverage.values()), [[1777, 861], [985, 503], [970, 499], [30, 12], [57, 21]])
    return rows, involved[rows], (original, own, both), coverage


def combine(ref, rows, affected, pred):
    original, own, both = pred
    value = logit(ref[rows])
    delta = 0.25 * (logit(pred[[2, 1]]) - logit(original))
    tab = np.tile(ref, (len(NAMES), 1))
    tab[:2, rows] = expit(value + delta)
    tab[2, rows] = 0.75 * ref[rows] + 0.25 * both
    focus = rows[affected]
    tab[3, focus] = tab[0, focus]
    assert ((tab > 0) & (tab < 1)).all()
    np.testing.assert_allclose(logit(tab[:2, rows]) - value, delta, atol=1e-8, rtol=0)
    return ref, tab


def positive(stats):
    first = stats["completed"]
    return bool(
        (np.subtract(first["fixed"], first["harmed"]) > 0).all() and min(first["by_split_log_gain"]) > 0
    )


def run():
    nc.init()
    x, y, g, ids = cv.b.load_manifest()
    n = len(y)
    ref = json.loads((cv.REPORT / "route_europa.json").read_text())
    old = json.loads((cv.REPORT / "nonpayer_context.json").read_text())
    assert ref["protocol"] == "3a504c7d" and old["protocol"] == nc.PROTOCOL
    path = cv.REPORT.parents[1] / ref["cache"]
    assert cv.b.sha256(path) == ref["sha256"]
    with np.load(path) as z:
        cv.equal(z["ids"], ids)
        cv.equal(z["panels"], ref["names"])
        base = z["dev"][[ref["names"].index(k) for k in PANELS]]
    cv.equal(((base >= 0.5) == y).sum(1), [7502, 7503])
    f = nc.sc.tw.folds(g, n)
    rows, affected, tables, coverage = designs(x, g, ids, n)
    cv.equal(list(tables[0]), old["fields"])
    assert old["seed"] == nc.SEED == 441 and cv.b.WEIGHT == old["weights"]
    print(coverage, flush=True)
    full, native, counts = [], [], {}
    for count, panel, reference in zip((6, 12), PANELS, base, strict=True):
        out, sizes = nc.forecast(tables, y, g, rows, f, count)
        hits = ((out >= 0.5) == y[rows]).sum(1)
        cv.equal(sizes, old["counts"][str(count)]["split"])
        cv.equal(hits[0], old["counts"][str(count)]["correct"][-1])
        whole = combine(reference, rows, affected, out)
        full.append(whole)
        native.append((out[0], out[[2, 1]]))
        counts[panel] = dict(
            native=hits.tolist(),
            reference=int(((reference >= 0.5) == y).sum()),
            corrected=((whole[1] >= 0.5) == y).sum(1).tolist(),
            affected_native=((out[:, affected] >= 0.5) == y[rows[affected]]).sum(1).tolist(),
        )
        print(panel, counts[panel], flush=True)
    assess = cv.up.sleep_propensity.assess
    independent, _ = assess(y[rows], g[rows], native, NATIVE)
    order, ok = assess(y, g[:n], full, NAMES)
    block, good = assess(y, (g[:n] - 1) // 128, full, NAMES)
    peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    passed = ok and good and positive(independent) and positive(order)
    report = dict(
        protocol=PROTOCOL,
        baseline=ref["protocol"],
        sha256=ref["sha256"],
        native_source=old["protocol"],
        seed=nc.SEED,
        weights=cv.b.WEIGHT,
        panels=PANELS,
        native_order=("original", "own_only", "completed"),
        methods=NAMES,
        coverage=coverage,
        counts=counts,
        independent=independent,
        order=order,
        block=block,
        peak_mib=peak,
        advance=bool(passed),
        limits="The two partitions share labels. Only the sleep field and its peer count change. Coverage lists training and test counts.",
    )
    (cv.REPORT / "sleep_completion.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("peak MiB", peak, "advance", passed, flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
