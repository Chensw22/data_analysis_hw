"""Cross-population age calibration using held-out residuals of paying passengers."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import upward_prices as up, signed_tariff
from experiments.local_d14.roster_contrasts import CACHE, REPORT, profiles

NAMES = ("paid", "through64", "earth", "other", "self", "reverse", "unpaid_to_paid")


def inputs():
    x, y, g, ids = up.booking3.load_manifest()
    n = len(y)
    saved = json.loads((REPORT / "upward_local.json").read_text())
    path = CACHE / saved["cache"]
    assert up.ar.sha256(path) == saved["sha256"]
    with np.load(path) as z:
        up.equal(g, z["group"])
        up.equal(ids, z["ids"])
        probs = np.stack([z[k][:n] for k in up.PANELS])
    up.equal(((probs >= 0.5) == y).sum(1), saved["correct_after"])
    return x, y, g, ids, probs


def blocks(x, y, g, ids, key):
    f, _, _ = up.late_transfer.inputs(key, ids, g, len(y))
    for k, (t, q, tr) in enumerate(signed_tariff.teachers(key, x, y, g, ids, f)):
        up.equal(t, np.flatnonzero(f != k))
        up.equal(q, np.flatnonzero(f == k))
        assert not np.intersect1d(g[t], g[q]).size
        yield t, q, tr


def run():
    x, y, g, ids, probs = inputs()
    age = x.Age.fillna(99).to_numpy(int)
    cell = profiles(x, g)[0]
    pay, zero = cell < 4, cell == 4
    eligible = (age >= 18) & (age <= 36)
    rng = np.random.default_rng(20270202)
    perm = np.array(
        [np.r_[rng.permutation(np.arange(18, 25)), rng.permutation(np.arange(25, 37))] for _ in range(999)]
    )
    controls = np.zeros((len(perm), 2))
    parts = []
    for key, p in zip(up.PANELS, probs, strict=True):
        out = np.tile(p, (len(NAMES), 1))
        for t, q, tr in blocks(x, y, g, ids, key):

            def estimate(use):
                k = age[t]
                r = np.bincount(k, (y[t] - tr) * use[t], minlength=100)
                w = np.bincount(k, tr * (1 - tr) * use[t], minlength=100)
                return r / (16 + w)

            shared = estimate(pay)
            own = estimate(zero)
            sources = (
                shared,
                shared,
                estimate(cell < 2),
                estimate((cell == 2) | (cell == 3)),
                own,
                -shared,
                own,
            )
            for j, adj in enumerate(sources):
                target = pay if j == 6 else zero
                span = (age >= 18) & (age <= 64) if j == 1 else eligible
                i = q[target[q] & span[q]]
                out[j, i] = expit(logit(p[i]) + adj[age[i]])
            i = q[zero[q] & eligible[q]]
            d = shared[perm[:, age[i] - 18]]
            v = expit(logit(p[i]) + d)
            controls[:, 0] += ((v >= 0.5) == y[i]).sum(1) - ((p[i] >= 0.5) == y[i]).sum()
            controls[:, 1] += np.log(np.where(y[i], v / p[i], (1 - v) / (1 - p[i]))).sum(1)
        parts.append((p, out))
    metrics, ok = up.sleep_propensity.assess(y, g, parts, NAMES)
    main = metrics[NAMES[0]]
    gains = np.subtract(main["fixed"], main["harmed"])
    ll = sum(np.log(np.where(y, b[0] / a, (1 - b[0]) / (1 - a))).sum() for a, b in parts)
    tails = (1 + (controls >= np.array([gains.sum(), ll]) - 1e-7).sum(0)) / 1000
    print("net, upper tails", gains, tails)
    rows = np.flatnonzero(eligible & zero)
    d = dict(
        protocol="3a110df1",
        panels=up.PANELS,
        order=["mean", "lower", "upper"],
        train=int((rows < len(y)).sum()),
        test=int((rows >= len(y)).sum()),
        metrics=metrics,
        permutation=dict(n=len(perm), order=["net", "log_gain"], upper_tail=tails.tolist()),
        advance=bool(ok and (tails <= 0.05).all()),
        limits="Age range and population were chosen using development outcomes. The six splits overlap.",
    )
    (REPORT / "age_transfer.json").write_text(json.dumps(d, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
