"""Transfer only the change in transport odds caused by matching deck tracks."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import matched_tracks as mt
from experiments.local_d15.track_probit import sc, lin, cv, ct

PROTOCOL = "fe98e1c7"
NAMES = ("full", "square_root", "fourth_root", "half_evidence", "previous", "reverse")


def update(p, base, bills, previous):
    clipped = np.clip(np.vstack([base, bills[:2]]), 1e-10, 1 - 1e-10)
    old, new, half = logit(clipped)
    delta = new - old
    steps = np.stack([delta, 0.5 * delta, 0.25 * delta, half - old, -delta])
    changed = expit(logit(p) + steps)

    def odds(x):
        return x / (1 - x)

    a, b, c = odds(clipped)
    ratio = b / a
    direct = odds(p) * np.stack([ratio, np.sqrt(ratio), np.sqrt(np.sqrt(ratio)), c / a, 1 / ratio])
    np.testing.assert_allclose(direct / (1 + direct), changed, rtol=0, atol=1e-12)
    np.testing.assert_allclose(previous, p + 0.25 * (bills[0] - base), rtol=0, atol=1e-11)
    return np.vstack([changed[:4], previous, changed[-1]])


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    pay, _, arrays = lin.design(x, g, ids)
    i = pay[pay < len(y)]
    f, final, _, hashes = sc.inputs(y, g, ids)
    material = mt.tp.context(g, pay, arrays)
    old = json.loads((cv.REPORT / "matched_tracks.json").read_text())
    assert old["protocol"] == mt.PROTOCOL and old["sources"] == hashes
    parts = []
    fees = x.TotalPaid.to_numpy(float)[i]
    assert np.all(fees > 0)
    band = np.floor(np.log(fees) / np.log(1.02)).astype(int)
    summary = {}
    for count, ref in zip((6, 12), final[1:], strict=True):
        mixed, native, checks = mt.tp.panel(args, pay, arrays, material, f % count, ref, mt.compare, mt.NAMES)
        cv.equal([a["over_01"] for a in checks], [a["over_01"] for a in old["fits"][str(count)]])
        out = np.tile(ref, (len(NAMES), 1))
        out[:, i] = update(ref[i], *native, mixed[1][0, i])
        parts.append((ref, out))
        changed = (out[0, i] >= 0.5) != (ref[i] >= 0.5)
        summary[count] = dict(
            changes=int(changed.sum()),
            orders=len(np.unique(g[i][changed])),
            bands=len(np.unique(band[changed])),
            max_shift=float(abs(out[0, i] - ref[i]).max()),
        )
    stats, ok = ct.summarize(y, g, final, parts, np.isin(np.arange(len(y)), i), NAMES)
    for key in old["stats"]["matched"]:
        cv.equal(stats["previous"][key], old["stats"]["matched"][key])
    amounts, pass_band = cv.up.sleep_propensity.assess(y[i], band, [(r[i], o[:, i]) for r, o in parts], NAMES)
    for name in NAMES:
        cv.equal(stats[name]["net_by_split"], np.subtract(amounts[name]["fixed"], amounts[name]["harmed"]))
        for key in ("net", "log_gain"):
            stats[name]["amount_" + key] = amounts[name][key]
    report = dict(
        protocol=PROTOCOL,
        matched=mt.PROTOCOL,
        sources=hashes,
        n=len(i),
        coverage=summary,
        stats=stats,
        advance=ok and pass_band,
        limits="Same outcomes support both booking partitions. A likelihood ratio in one algorithm is not guaranteed to be incremental to the whole stack.",
    )
    (cv.REPORT / "track_odds.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
