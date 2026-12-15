"""Keep deck in both models while replacing the learned number and side effects."""

import json
import resource
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import masked_transfer as mt
from experiments.local_d15.masked_transfer import trees, cv, loc, po

PROTOCOL = "bbf48047"
NAMES = ("replace", "paid", "nonpayer", "mix", "uncentered", "removed")


def designs(x, g, ids):
    assert "Name" not in x and "Transported" not in x
    region = np.eye(6)[cv.at.profiles(x, g)[0]]
    frames = (x.drop(columns=["Side", "CabinNumber"]), x)
    assert all("Deck" in d.columns for d in frames)
    return [np.c_[trees.table(ids, frame=d), region] for d in frames]


def panel(X, y, g, geometry, f, ref, deck, *, components=False):
    pair = np.full((2, len(y)), np.nan)
    for k in np.unique(f):
        t = np.flatnonzero(f != k)
        q = np.flatnonzero(f == k)
        assert not np.intersect1d(g[t], g[q]).size
        for j, design in enumerate(X):
            fit = trees.model(design[t], y[t], 1401)
            pair[j, q] = expit(trees.prediction(fit, design[q]))
    assert ((pair > 0) & (pair < 1)).all()
    calculated, valid = mt.transfer(geometry, y, g, f, pair, deck)
    cv.equal(valid, geometry[3][: len(y)])
    cv.equal(valid, np.isin(deck, ["F", "G"]))
    paid = geometry[2][: len(y)] % 2 == 1
    adjusted, raw = calculated[0], calculated[mt.NAMES.index("distant")]
    cv.equal(calculated[mt.NAMES.index("direct"), valid], pair[1, valid])
    out = np.tile(ref, (len(NAMES), 1))
    change = 0.25 * (logit(adjusted[valid]) - logit(pair[1, valid]))
    out[0, valid] = expit(logit(ref[valid]) + change)
    out[1, paid] = out[0, paid]
    out[2, ~paid] = out[0, ~paid]
    out[3, valid] = 0.75 * ref[valid] + 0.25 * adjusted[valid]
    for dest, alt in zip(out[4:], (raw, pair[0]), strict=True):
        dest[valid] = expit(logit(ref[valid]) + 0.25 * (logit(alt[valid]) - logit(pair[1, valid])))
    assert ((out > 0) & (out < 1)).all()
    cv.equal(out[0], np.where(paid, out[1], out[2]))

    # Check the same transfer by multiplying probability ratios.
    def ratio(p):
        return p / (1 - p)

    np.testing.assert_allclose(
        ratio(out[0, valid]),
        ratio(ref[valid]) * (ratio(adjusted[valid]) / ratio(pair[1, valid])) ** 0.25,
        rtol=1e-8,
    )
    native = {}
    for key, m in (("all", valid), ("paid", valid & paid), ("nonpayer", valid & ~paid)):
        native[key] = {k: po.paired(y, m, r, adjusted) for k, r in zip(("deck", "full"), pair, strict=True)}
    if components:
        return out, native, pair[1], adjusted
    return out, native


def run():
    args, panels, folds, current, _, _, sources = loc.ps.references()
    x, y, g, ids = args
    n = len(y)
    data = designs(x, g, ids)
    geometry = loc.design(x, g, ids, n)
    deck = x.Deck.fillna("").to_numpy()[:n]
    _, _, group, known, target, _, _ = geometry
    assert not (known & target).any()
    counts = [
        np.bincount(v[m], minlength=4).tolist() for v, m in ((group[:n], known[:n]), (group[n:], known[n:]))
    ]
    parts = []
    native = {}
    for name, f, ref in zip(panels, folds, current, strict=True):
        out, details = panel(data, y, g, geometry, f, ref, deck)
        parts.append((ref, out))
        native[name] = details
        print(name, details["all"]["full"], po.paired(y, known[:n], ref, out[0]), flush=True)
    stats = loc.ps.evaluate(args, folds, panels, parts, NAMES)
    scores = {
        metric: float(np.mean([v["all"]["full"][metric] for v in native.values()]))
        for metric in ("net", "log_gain")
    }
    stats.update(
        protocol=PROTOCOL,
        sources=sources,
        methods=NAMES,
        panels=panels,
        counts=counts,
        groups=["F_nonpayer", "F_paid", "G_nonpayer", "G_paid"],
        native=native,
        native_means=scores,
        advance=bool(stats["advance"] and min(scores.values()) > 0),
        peak_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20),
        limits="Order-held tree comparisons share the same development data. No originally missing cabins enter the target set.",
    )
    print(scores, stats["advance"], flush=True)
    (cv.REPORT / "conditional_position.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
