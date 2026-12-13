"""Offsets in the distribution of log bill ratios across separate bookings."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from threadpoolctl import threadpool_limits
from experiments.local_d14 import child_gap
from experiments.local_d14.child_gap import PANELS, save
from experiments.local_d14.roster_contrasts import (
    CACHE,
    FEES,
    align,
    combine,
    compare,
    evaluate,
    odds,
    profiles,
    score,
    sha256,
    signals,
    single,
)

SOURCE = CACHE / "child_gap.npz"
MARS = 0.09390
EARTH = (0.02210, 0.09295, 0.11495)


def load():
    x, y, g, ids, refs, hard, blocks = child_gap.load()
    n = len(y)
    with np.load(SOURCE) as z:
        for k, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[k], v)
        for k in PANELS:
            refs[k] = z["chosen" if k == "mixed" else k]
            hard &= (refs[k][:n] >= 0.5) != y
    assert hard.sum() == 718
    return x, y, g, ids, refs, hard, blocks


def inputs(x, g):
    cell = profiles(x, g)[0]
    fees = x[FEES].to_numpy(float)
    value = fees.sum(1) + 0.5 * (fees > 0).sum(1)
    service = fees[:, [0, 3, 4]].sum(1) > fees[:, [1, 2]].sum(1)
    valid = np.isfinite(value)
    return g, value, service, (cell == 2) & valid, (cell < 2) & valid


def peaks(g, value, pool):
    # Unlabeled histogram. Limit working memory by processing 128 queries at once.
    rows = np.flatnonzero(pool)
    bins = 20000
    mass = np.zeros(bins // 3)
    for start in range(0, len(rows), 128):
        q = rows[start : start + 128]
        gaps = np.log(value[q, None] / value[rows])
        keep = (gaps > 0) & (g[q, None] != g[rows])
        k = np.rint(gaps[keep] * bins).astype(int)
        mass += np.bincount(k, minlength=len(mass))[: len(mass)]
    delta = gaussian_filter1d(mass, 12) - gaussian_filter1d(mass, 95)
    modes = find_peaks(delta, distance=80)[0]
    return (modes[np.argsort(-delta[modes])][:10] / bins).tolist()


def counts(g, value, pool, offsets, radius=1.0, ref=None):
    i = np.flatnonzero(pool)
    j = i if ref is None else i[ref[i]]
    j = j[np.argsort(value[j])]
    center = np.exp(offsets)[:, None] * value[i]
    lo = np.searchsorted(value[j], center - radius)
    hi = np.searchsorted(value[j], center + radius, side="right")
    # Subtract every hit belonging to the query's own booking, including the query.
    n = hi - lo
    order = np.argsort(g[j])
    sizes = np.bincount(g[j], minlength=g.max() + 1)
    starts = np.cumsum(sizes) - sizes
    for k in range(int(sizes.max())):
        valid = sizes[g[i]] > k
        ix = order[starts[g[i[valid]]] + k]
        n[:, valid] -= (lo[:, valid] <= ix) & (ix < hi[:, valid])
    assert n.min() >= 0
    out = np.zeros((len(offsets), len(g)))
    out[:, i] = n
    return out


def design(data, radius=1.0, ref=None, offset=0.0):
    g, value, service, mars, earth = data
    d, z = counts(g, value, mars, [-MARS - offset, 0], radius, ref)
    m = np.log1p(d) - np.log1p(z)
    a, b, c = np.array(EARTH) + offset
    down, up, low, high, left, right, same = counts(g, value, earth, [-a, a, -b, b, -c, c, 0], radius, ref)
    gain = np.log1p(down + high) - np.log1p(same + (left + right) / 2)
    e = gain / (1 + np.log1p(up + low))
    return np.array([m, e]) * service


def fit(z, blocks, n, penalty=16):
    pair = signals(z, blocks, n, penalty)
    return combine(single(pair, 0), single(pair, 1), np.add)


def training_only(data, blocks, n):
    g = data[0]
    out = {}
    for name, t, q, d, w in blocks:
        assert not np.intersect1d(g[t], g[q]).size
        train = np.zeros(len(g), bool)
        train[t] = True
        z = design(data, ref=train)
        a = z[:, t]
        coef = (a @ d) / (16 + a**2 @ w)
        out.setdefault(name, np.full(len(g), np.nan))[q] = coef @ z[:, q]
    return align(out, n), out["full"][n:]


def run():
    x, y, g, ids, refs, hard, blocks = load()
    n = len(y)
    data = inputs(x, g)
    names = ("mars", "earth")
    modes = {name: peaks(g, data[1], region) for name, region in zip(names, data[3:], strict=True)}
    assert MARS in modes["mars"] and set(EARTH) <= set(modes["earth"])
    z = design(data)
    main = fit(z, blocks, n)
    stats = evaluate(y, g, refs, hard, main)
    old, new = np.ones((2, n), bool)
    for key in PANELS:
        old &= (refs[key][:n] >= 0.5) != y
        new &= (odds(refs[key][:n]) + main[0][key] >= 0) != y
        if key != "mixed":
            tag = "fresh" if key == "aligned" else key
            folds = [compare(y, refs[key], main[0][key], q)["net"] for k, _, q, _, _ in blocks if k == tag]
            assert sum(folds) == stats[key]["net"]
            stats[key]["by_fold"] = folds
        print(key, stats[key]["correct"], stats[key]["net"], stats[key]["log_gain"])
    controls = {}
    for name, feature in zip(names, z, strict=True):
        part = signals(feature, blocks, n, 16)
        use = feature[n:] != 0
        controls[name] = dict(
            score=score(y, refs, part),
            nonzero_train=int((feature[:n] != 0).sum()),
            nonzero_test=int(use.sum()),
            coefficient=float(np.mean(part[1][use] / feature[n:][use])),
        )
    for r in (0.5, 0.75, 1.25, 1.5, 2.0):
        controls[f"radius_{r}"] = score(y, refs, fit(design(data, r), blocks, n))
    for penalty in (8, 32):
        controls[f"penalty_{penalty}"] = score(y, refs, fit(z, blocks, n, penalty))
    for offset in (-0.008, -0.004, -0.002, -0.001, 0.001, 0.002, 0.004, 0.008):
        controls[f"shift_{offset}"] = score(y, refs, fit(design(data, offset=offset), blocks, n))
    controls["training_pool"] = score(y, refs, training_only(data, blocks, n))
    result = dict(
        method="Within origin, compare cross-booking counts near multiplicatively shifted vs original bills. Complete personal-service-majority bills only. One coefficient per origin on inner training residuals, penalty 16.",
        limits="Exploratory choices after screening ratio peaks, labels, fee types, radii and transformations on these passengers. Unlabeled features include the full manifest. The training-pool control restricts neighbors, keeping offsets fixed. No independent holdout.",
        source=sha256(SOURCE),
        log_ratio_peaks=modes,
        before=int(old.sum()),
        after=int(new.sum()),
        recovered=int((old & ~new).sum()),
        introduced=int((new & ~old).sum()),
        persistent_before=int(hard.sum()),
        persistent_after=int((hard & new).sum()),
        validation=stats,
        score_fields=["net", "log_gain"],
        controls=controls,
    )
    save("bill_ratios", ids, y, g, refs, np.any(z != 0, axis=0), main, result, keys=PANELS)
    print(result["test"], result["after"], result["persistent_after"], controls["training_pool"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
