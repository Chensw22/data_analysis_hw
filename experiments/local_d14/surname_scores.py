"""Cross-fit visible peer predictions weighted by within-booking surname matches."""

import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import age_transfer as at, companion_sleep
from experiments.local_d14.roster_contrasts import REPORT, profiles

NAMES = ("signed", "unsigned", "paid", "unpaid", "names", "center", "adults")
REPEATS = 255


def features(x, ids, g, n):
    rows, i, j, names, _, size = companion_sleep.design(x, ids, g)
    use = (i < n) & (names[i] >= 0) & (names[j] >= 0)
    i, j = i[use], j[use]
    assert max(j) < n and np.all(i != j)
    rows = rows[rows < n]
    target = np.searchsorted(rows, i)
    np.testing.assert_array_equal(rows[target], i)
    mat = csr_matrix((1 / (size[i] - 1), (np.arange(len(i)), target)), shape=(len(i), len(rows)))
    rng = np.random.default_rng(20270203)
    table = np.tile(names[:n], (REPEATS + 1, 1)).astype(np.int16)
    members = np.unique(np.r_[i, j])
    for group in np.unique(g[members]):
        part = members[g[members] == group]
        if len(np.unique(names[part])) > 1:
            table[1:, part] = rng.permuted(table[1:, part], axis=1)
    signs = np.where(table[:, i] == table[:, j], 1.0, -1.0)
    payer = profiles(x, g)[0][j] < 4
    adult = x.Age.to_numpy() >= 18
    sign = signs[0]

    def make(p, center):
        v = p[j] - 0.5
        sv = sign * v
        controls = np.stack(
            [
                v,
                sv * payer,
                sv * ~payer,
                sign,
                sign * (p[j] - center),
                sv * np.where(adult[i] & adult[j], -1, 1),
            ]
        )
        return np.vstack([sv, controls, signs[1:] * v]) @ mat

    return rows, make


def run():
    x, y, g, ids, base = at.inputs()
    n = len(y)
    rows, make = features(x, ids, g, n)
    results = []
    gains = np.zeros((1 + REPEATS, 2))
    slopes = []
    for key, p in zip(at.up.PANELS, base, strict=True):
        out = np.tile(p, (len(NAMES), 1))
        for t, q, tr in at.blocks(x, y, g, ids, key):
            # Each directed edge stays inside one order, hence inside one (sub)fold.
            pred = p.copy()
            pred[t] = tr
            z = make(pred, tr.mean())
            train = np.isin(rows, t)
            a, b = rows[train], rows[~train]
            assert np.isin(b, q).all()
            design = z[:, train]
            slope = design @ (y[a] - pred[a]) / (16 + design**2 @ (pred[a] * (1 - pred[a])))
            slopes.append(float(slope[0]))
            prob = expit(logit(p[b]) + slope[:, None] * z[:, ~train])
            out[:, b] = prob[: len(NAMES)]
            u = prob[np.r_[0, len(NAMES) : len(prob)]]
            gains[:, 0] += ((u >= 0.5) == y[b]).sum(1) - ((p[b] >= 0.5) == y[b]).sum()
            gains[:, 1] += np.log(np.where(y[b], u / p[b], (1 - u) / (1 - p[b]))).sum(1)
        results.append((p, out))
    metrics, ok = at.up.sleep_propensity.assess(y, g, results, NAMES)
    m = metrics["signed"]
    assert gains[0, 0] == np.subtract(m["fixed"], m["harmed"]).sum()
    tails = (gains >= gains[0] - 1e-8).mean(0)
    report = dict(
        protocol="9b28c6f1",
        panels=at.up.PANELS,
        rows=len(rows),
        metrics=metrics,
        order=["mean", "lower", "upper"],
        slopes=np.round(slopes, 4).tolist(),
        shuffle=dict(repeats=REPEATS, order=["net", "log_gain"], p=tails.tolist()),
        advance=bool(ok and np.all(tails <= 0.05)),
        limits="Development outcomes were used in selecting this contrast. All panels reuse the same orders.",
    )
    print(report["shuffle"], report["slopes"])
    (REPORT / "surname_scores.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
