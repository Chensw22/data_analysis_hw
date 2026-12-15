"""Bound the transport update by the matched estimate to avoid duplicating earlier moves."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15.track_odds import lin, cv, sc, mt, ct

PROTOCOL = "5ad57134"
NAMES = ("bounded", "half", "probability", "inside", "full")


def update(ref, a, b):
    u, v = logit(np.clip([a, b], 1.0e-10, 1 - 1.0e-10))
    r = logit(ref)
    s = v - u
    gain = np.sign(s) * np.minimum(abs(s), np.maximum(0, np.sign(s) * (v - r)))
    out = np.where(gain == 0, ref, expit(r + gain))
    full = expit(r + s)

    # Equivalently project the matched probability onto the interval
    # between the reference prediction and the unconstrained update.
    def cap(end):
        return np.clip(b, np.minimum(ref, end), np.maximum(ref, end))

    np.testing.assert_allclose(out, cap(full), rtol=0, atol=1e-12)
    inside = (r >= np.minimum(u, v)) & (r <= np.maximum(u, v))
    return np.stack([out, expit(r + 0.5 * gain), cap(ref + b - a), np.where(inside, b, ref), full])


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    f, final, _, hashes = sc.inputs(y, g, ids)
    pay, _, arrays = lin.design(x, g, ids)
    i = pay[pay < len(y)]
    material = mt.tp.context(g, pay, arrays)
    old = json.loads((cv.REPORT / "track_odds.json").read_text())
    assert old["sources"] == hashes and old["matched"] == mt.PROTOCOL
    coverage = {}
    parts = []
    for count, ref in zip((6, 12), final[1:], strict=True):
        _, (a, v), _ = mt.tp.panel(args, pay, arrays, material, f % count, ref, mt.compare, mt.NAMES)
        b = v[0]
        out = np.tile(ref, (len(NAMES), 1))
        out[:, i] = update(ref[i], a, b)
        parts.append((ref, out))
        changed = (a >= 0.5) != (b >= 0.5)
        good = (b >= 0.5) == y[i]
        covered = (b >= 0.5) == (ref[i] >= 0.5)
        impact = (out[:, i] >= 0.5) != (ref[i] >= 0.5)
        assert not (impact[0] & ~impact[-1]).any()
        skipped = impact[-1] & ~impact[0]
        coverage[count] = [
            int(m.sum())
            for m in (changed & good, changed & good & covered, changed & ~good, changed & ~good & covered)
        ]
        print(count, coverage[count], skipped.sum(), flush=True)
    cv.equal(np.sum(list(coverage.values()), axis=0), [49, 40, 20, 5])
    stats, ok = ct.summarize(y, g, final, parts, np.isin(np.arange(len(y)), i), NAMES)
    band = np.floor(np.log(x.TotalPaid.to_numpy(float)[i]) / np.log(1.02)).astype(int)
    by_cost, valid = cv.up.sleep_propensity.assess(y[i], band, [(p[i], v[:, i]) for p, v in parts], NAMES)
    for key in NAMES:
        for field in ("net", "log_gain"):
            stats[key]["amount_" + field] = by_cost[key][field]
    assert stats["full"] == old["stats"]["full"]
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        matched=mt.PROTOCOL,
        coverage=coverage,
        order=["fixed", "fixed_already", "harmed", "harmed_already"],
        stats=stats,
        advance=ok and valid,
        limits="The coverage counts and component performance on both partitions were inspected before the bounded update.",
    )
    (cv.REPORT / "bounded_tracks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
