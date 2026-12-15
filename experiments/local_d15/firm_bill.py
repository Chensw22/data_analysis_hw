"""Check whether a high-confidence two-state model can veto unstable ranking changes."""

import json
import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import within_risk as wr

fs, tr, ps, cv = wr.fs, wr.tr, wr.ps, wr.cv
PROTOCOL = "67f08019"
NAMES = ("confident", "p70", "p75", "p85", "p90", "up", "down", "soft", "uncentered")
SEED = 20270409


def panel(r, i, tags, values, cell, complete):
    trial = wr.panel(r, i, tags, values, cell, complete)
    m = values[3]
    conf = np.maximum(m, 1 - m)
    v = trial[0, i]
    p = r[i]

    def accept(t):
        return np.where(conf >= t, v, p)

    exc = accept(0.80)
    soft = tr.shift(p, (logit(v) - logit(p)) * (2 * m - 1) ** 2)
    items = [accept(t) for t in (0.8, 0.7, 0.75, 0.85, 0.9)] + [
        np.maximum(p, exc),
        np.minimum(p, exc),
        soft,
        np.where(conf >= 0.8, trial[-1, i], p),
    ]
    out = np.tile(r, (len(NAMES), 1))
    out[:, i] = np.stack(items)
    cv.equal((out[0] >= 0.5) != (r >= 0.5), ((out[5] >= 0.5) != (r >= 0.5)) | ((out[6] >= 0.5) != (r >= 0.5)))
    cv.equal((out[0, i] >= 0.5) != (p >= 0.5), ((v >= 0.5) != (p >= 0.5)) & ((m <= 0.2) | (m >= 0.8)))
    assert ((out > 0) & (out < 1)).all()
    return out, trial[0]


def signed(g, y, parts):
    d = np.stack([((out[:7] >= 0.5) == y).astype(int) - ((r >= 0.5) == y) for r, out in parts]).sum(0)
    _, idx = np.unique(g[: len(y)], return_inverse=True)
    net = np.column_stack([np.bincount(idx, weights=x) for x in d])
    cv.equal(net[:, 0], net[:, 5] + net[:, 6])
    nonzero = net[(net != 0).any(1)]
    scale = np.linalg.norm(nonzero, axis=0)
    assert (scale > 0).all()
    obs = nonzero.sum(0) / scale
    rng = np.random.default_rng(SEED)
    sim = (2 * rng.integers(0, 2, (19999, len(nonzero)), dtype=np.int8) - 1) @ nonzero / scale

    def tail(s):
        return ((1 + (s >= obs - 1.0e-12).sum(0)) / 20000).tolist()

    return dict(
        names=NAMES[:7],
        seed=SEED,
        draws=len(sim),
        active=(net != 0).sum(0).tolist(),
        score=obs.tolist(),
        raw=tail(sim),
        max_adjusted=tail(sim.max(1, keepdims=True)),
    )


def run():
    args, cell, panels, folds, ref, sources, z = fs.references()
    x, y, g, ids = args
    n = len(y)
    pay = ps.lin.design(x, g, ids)[0]
    i = z["paid"]
    comp = np.isin(i, pay)
    old = fs.rb.report("within_risk")
    assert old["protocol"] == wr.PROTOCOL
    prior = old["order"]["spline"]
    parts = []
    for j, (name, f, r) in enumerate(zip(panels, folds, ref, strict=True)):
        out, u = panel(r, i, f[i], z["dev"][1, j], cell, comp)
        raw = ps.po.paired(y, slice(None), r, u)
        cv.equal([raw["fixed"], raw["harmed"]], [prior["fixed"][j], prior["harmed"][j]])
        assert abs(raw["log_gain"] - prior["by_split_log_gain"][j]) < 6e-5
        parts.append((r, out))
        print(name, ps.po.paired(y, slice(None), r, out[0]), flush=True)
    r = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    sel = z["rows"] >= n
    ask = z["rows"][sel]
    test, check = panel(r, ask, np.zeros(len(ask), int), z["full"][1][:, sel], cell, np.isin(ask, pay))
    for k, v in tr.formal(r[n:], check[None, n:], z).items():
        cv.equal(v[0], old["formal"][k][0])
    result = tr.assess(args, cell, panels, folds, ref, z, parts, NAMES)
    row = result["order"]["confident"]
    cv.equal([sum(row["fixed"]), sum(row["harmed"])], [57, 26])
    result.update(
        protocol=PROTOCOL,
        methods=NAMES,
        panels=panels,
        sources=sources,
        formal=tr.formal(r[n:], test[:, n:], z),
        randomization=signed(g, y, parts),
        limits="Exploratory. Threshold chosen after observing validation errors. Sign changes by booking use the same sign across splits and methods, but cannot address all prior selection or shared training sets.",
    )
    (cv.REPORT / "firm_bill.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
