"""Check whether cross-fitted Europa same-price deck evidence carries over to transport."""

import json
import numpy as np
from scipy.special import expit, ndtr
from threadpoolctl import threadpool_limits
from experiments.local_d15 import europa_bands as eb, spending_power as sp
from experiments.local_d15.track_probit import sc, cv, ct

PROTOCOL = "2e2ab66d"
NAMES = ("aligned", "plain", "raw", "blocks", "random")


def columns():
    idx, g, folds, arrays = eb.data()
    Y = arrays[-1]
    signals = []
    old = json.loads((cv.REPORT / "europa_bands.json").read_text())
    assert old["same"] and old["protocol"] == eb.PROTOCOL
    for key in ("blocks", "random"):
        q, p = eb.panel(g, folds[key], arrays)
        cv.equal(q, np.arange(len(g)))
        observed = (Y * p[:3]).sum(2)
        s = np.log(observed[1:] / observed[0])
        np.testing.assert_allclose(
            s.sum(1),
            [old["stats"][key][name]["vs_base"][0] for name in ("same", "raw")],
            rtol=0,
            atol=0.00006,
        )
        signals.append(s)
    (a, b), (c, d) = signals
    return idx, g, np.stack([0.5 * (a + c), np.zeros_like(a), 0.5 * (b + d), a, c])


def prob(theta, arrays):
    a, b, u, _ = sp.parts(theta, arrays)
    w = expit(u)
    return (1 - w) * ndtr(a) + w * ndtr(b)


def forecast(y, g, f, design, signals):
    i, h, arrays = design
    inside = np.flatnonzero(i < len(y))
    keep = inside[h[inside] == 2]
    target = i[keep]
    trained = i[inside]
    pred = np.full((len(NAMES), len(keep)), np.nan)
    slopes = []
    for k in np.unique(f):
        t = inside[f[trained] != k]
        q = np.flatnonzero(f[target] == k)
        assert not np.intersect1d(g[i[t]], g[target[q]]).size
        row = []
        for j, col in enumerate(signals):
            X = arrays[0]
            if NAMES[j] != "plain":
                z = np.zeros(len(i))
                z[h == 2] = col
                X = np.c_[X, z]
            a = [X, *arrays[1:]]
            _, theta = sp.fit([v[t] for v in a], y[i[t]])
            pred[j, q] = prob(theta, [v[keep[q]] for v in a])
            row.append(None if NAMES[j] == "plain" else round(float(theta[X.shape[1] - 1]), 6))
        slopes.append(row)
        print(len(np.unique(f)), k, row, flush=True)
    assert np.isfinite(pred).all() and len(target) == 944
    return target, pred, slopes


def run():
    index, orders, signals = columns()
    x, y, g, ids = cv.b.load_manifest()
    f, final, _, hashes = sc.inputs(y, g, ids)
    design = sp.design(x, g, ids)
    i, h, _ = design
    cv.equal(i[h == 2], index)
    cv.equal(g[index], orders)
    parts = []
    native = []
    additions = []
    fits = {}
    for count, ref in zip((6, 12), final[1:], strict=True):
        target, pred, fits[count] = forecast(y, g, f % count, design, signals)
        out = np.tile(ref, (len(NAMES), 1))
        out[:, target] = 0.75 * ref[target] + 0.25 * pred
        parts.append((ref, out))
        native.append((pred[1], pred[[0, 2, 3, 4]]))
        additions.append((out[1, target], out[[0, 2, 3, 4]][:, target]))
    stats, full = ct.summarize(y, g, final, parts, np.isin(np.arange(len(y)), target), NAMES)
    old = json.loads((cv.REPORT / "spending_power.json").read_text())["sixfold"]["europa"]
    for key in ("fixed", "harmed", "by_split_log_gain"):
        cv.equal(stats["plain"][key][0], old[key][0])

    def diff(pairs):
        results, _ = cv.up.sleep_propensity.assess(y[target], g[target], pairs, NAMES[:1] + NAMES[2:])
        for s in results.values():
            s["net_by_split"] = np.subtract(s["fixed"], s["harmed"]).tolist()
        return results

    new = diff(additions)
    a = new["aligned"]
    passes = min(a["net_by_split"]) > 0 and min(a["by_split_log_gain"]) > 0
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        names=NAMES,
        stats=stats,
        vs_plain=new,
        native=diff(native),
        fits=fits,
        advance=bool(full and passes),
        limits="The sixfold plain control was inspected beforehand. Both partitions share passengers and all auxiliary folds use visible fields from both manifests.",
    )
    (cv.REPORT / "europa_transfer.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
