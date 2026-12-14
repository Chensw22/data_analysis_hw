"""Train three regional classifiers with out-of-booking features from the two-state model."""

import json
import resource
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import linear_location as lin
from experiments.local_d15.linear_location import cv, dr

FIELDS = ["low_response", "high_response", "upper_state", "two_state"]
ARMS = ["stack", "original", "probit", "both"]
SEED = 20270211


def features(arrays, index, orders, train, query, labels):
    assert labels.shape == train.shape
    assert not np.intersect1d(orders[train], orders[query]).size
    groups, inverse = np.unique(orders[train], return_inverse=True)
    fold = (np.random.default_rng(SEED).permutation(len(groups)) % 3)[inverse]
    output = np.full((len(index), 4), np.nan)
    empty = np.empty(0, int)
    for part in [0, 1, 2, None]:
        keep = fold != part if part is not None else np.ones(len(train), bool)
        hold = train[~keep] if part is not None else query
        t = train[keep]
        assert not np.intersect1d(orders[t], orders[hold]).size
        a, b, w, _ = lin.components(t, hold, empty, arrays, labels[keep], empty, "separate")
        assert np.isnan(output[hold]).all()
        output[hold] = np.c_[a, b, w, ((1 - w) * a + w * b).clip(1e-9, 1 - 1e-9)]
    assert np.isfinite(output).all()
    return output


def classify(tab, cell, fit, labels, ask):
    assert len(fit) == len(labels)
    out = np.full(len(ask), np.nan)
    for c in range(3):
        take = cell[fit] == c
        use = cell[ask] == c
        out[use] = cv.b.forecast(tab.iloc[fit[take]], labels[take], tab.iloc[ask[use]], 441)[:, 1]
    assert np.all((out > 0) & (out < 1))
    return out


def run():
    import torch

    sys.path.insert(0, str(cv.b.SOURCE / "packages"))
    from causilo.v1_5.execution import memory

    torch.set_num_threads(3)
    memory.EXECUTION_MEMORY_FRACTION = 0.12
    assert cv.b.sha256(cv.b.SOURCE / "model.safetensors") == cv.b.WEIGHT
    x, y, g, ids, probs = cv.at.inputs()
    pay, _, arrays = lin.design(x, g, ids)
    i = pay[pay < len(y)]
    cell = cv.at.profiles(x, g)[0]
    old = dr.scores(x, y, g, ids)[0]
    tab = dr.ar.tables(x, g)[0][1]
    with np.load(dr.PATH) as src:
        cv.equal(ids, src["ids"])
        tab[["price_prior", "price_posterior"]] = src["columns"]
    assert tab.shape[1] == 21 and "Transported" not in tab
    valid = np.flatnonzero(cell[: len(y)] < 3)
    ref = json.loads((cv.REPORT / "linear_location.json").read_text())["totals"]
    native, local, vs, totals = [], [], [], {}
    start = time.monotonic()
    for name, f, base in lin.panels(y, g, ids, probs):
        prev, new, prob = np.full((3, len(i)), np.nan)
        for k in np.unique(f):
            t, q = np.flatnonzero(f[i] != k), np.flatnonzero(f[i] == k)
            fit, ask = valid[f[valid] != k], valid[f[valid] == k]
            assert not np.intersect1d(g[fit], g[ask]).size
            inputs = features(arrays, i, g[i], t, q, y[i[t]])
            prob[q] = inputs[q, -1]
            if name in old:
                prev[q] = old[name][1, i[q]]
            if name not in old or (name == "aligned" and k == 0):
                check = classify(tab, cell, fit, y[fit], ask)[np.searchsorted(ask, i[q])]
                if name in old:
                    np.testing.assert_allclose(prev[q], check, atol=3e-6, rtol=0)
                prev[q] = check
            full = tab.copy()
            full.loc[i, FIELDS] = inputs
            assert full.shape[1] == 25
            cv.equal(np.flatnonzero(full[FIELDS].notna().all(axis=1)), i)
            new[q] = classify(full, cell, fit, y[fit], ask)[np.searchsorted(ask, i[q])]
            peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
            print(name, k, peak, "MiB", round(time.monotonic() - start, 1), "s", flush=True)
        assert np.isfinite([prev, new, prob]).all()
        raw = np.stack([new, prev, prob, (new + prob) / 2])
        mix = 0.75 * base[i] + 0.25 * raw
        hits = ((raw >= 0.5) == y[i]).sum(1)
        correct = ((mix >= 0.5) == y[i]).sum(1)
        assert hits[2] == ref[name]["native"][1] and correct[2] == ref[name]["mixed"][1]
        totals[name] = dict(
            native=hits.tolist(),
            base=int(((base >= 0.5) == y).sum()),
            all_passengers=(correct - ref[name]["base"] + ((base >= 0.5) == y).sum()).tolist(),
        )
        print(name, totals[name], flush=True)
        native.append((prev, new[None, :]))
        local.append((base[i], mix))
        vs.append((mix[2], mix[[0, 3]]))

    def summarize(k):
        def score(part, names):
            return cv.up.sleep_propensity.assess(y[i], g[i], part[k], names)[0]

        return dict(
            native=score(native, ["stack"])["stack"],
            local=score(local, ARMS),
            vs_probit=score(vs, ["stack", "both"]),
        )

    earlier, last = summarize(slice(None, -1)), summarize(slice(-1, None))
    advance = all(
        earlier["local"]["stack"][m][1] > 0
        and earlier["native"][m][0] > 0
        and all(v["vs_probit"]["stack"][m][0] > 0 for v in (earlier, last))
        for m in ("net", "log_gain")
    )
    before = np.stack([a >= 0.5 for a, _ in local]) == y[i]
    after = np.stack([a >= 0.5 for _, a in local], axis=1) == y[i]
    result = dict(
        protocol="5431751f",
        seed=SEED,
        arms=ARMS,
        periods=list(totals),
        n=len(i),
        fields=FIELDS,
        peak_mib=peak,
        totals=totals,
        common_wrong=(~after.any(1)).sum(1).tolist(),
        recovered=(~before.any(0) & after.all(1)).sum(1).tolist(),
        lost=(before.all(0) & ~after.any(1)).sum(1).tolist(),
        order=["mean", "lower", "upper"],
        previous=earlier,
        sixfold=last,
        advance=advance,
        limits="Overlapping development splits. Fit-specific response features exclude the outer query and each inner query booking.",
    )
    (cv.REPORT / "regional_probit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
