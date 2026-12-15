"""Integrate missing charges using the original, adjusted or combined reference bills."""

import json
import numpy as np
from scipy.special import expit, ndtr
from threadpoolctl import threadpool_limits
from experiments.local_d15 import aligned_missing as am, partial_charge as pc
from experiments.local_d15.track_probit import ss, tw, cv, lin, ct, sc, EMPTY

PROTOCOL = "de2f32fb"
NAMES = ("mix", "aligned", "reversed")


def material(x, g, ids, n):
    data, bank, all_rows, service = pc.inputs(x, g)
    rows = all_rows[all_rows < n]
    pay, _, arrays = lin.design(x, g, ids)
    cv.equal(pay, bank)
    assert len(rows) == 368 and (pay < n).sum() == 3200
    paid, space, context, item, donors = pc.partial_design(x, g, data, pay, rows, service)
    blocks = []
    for (name, i, _, groups, fields), (t, q, w, _, cost) in zip(am.data(), donors):
        cv.equal(g, groups)
        cv.equal(i, pay[t])
        assert np.isnan(fields[0][rows[q], item[q]]).all()
        _, a, scale, support = am.kernels(i, rows[q], item[q], *fields, g=g)

        def estimate(factor):
            _, prior, lo, hi = support(factor)
            mass = hi**a - lo**a
            weights = prior * mass
            assert not weights[g[i] == g[rows[q], None]].any()
            mean = a / (a + 1) * (hi ** (a + 1) - lo ** (a + 1)) / np.where(mass > 0, mass, 1.0)
            return weights, np.maximum(0, mean - 0.5)

        weights, amounts = map(np.stack, zip(*(estimate(v) for v in (1.0, scale, 1 / scale)), strict=True))
        np.testing.assert_allclose(amounts[0], cost, atol=1.0e-10, rtol=0)
        np.testing.assert_allclose(weights[0] / weights[0].sum(1, keepdims=True), w[0], atol=1.0e-12, rtol=0)
        blocks.append((t, q, weights, amounts))
        print(name, len(t), len(q), flush=True)
    return rows, pay, arrays, (paid, space, context, item, blocks)


def integrate(design, arrays, params, ask):
    paid, space, context, service, blocks = design
    b, d, e, gap = params
    split = context.shape[1]
    lookup = arrays[-1] + arrays[-2][:, split:] @ e[split:]
    base = paid @ b + space @ d
    out = np.full((4, len(ask)), np.nan)
    for t, q, weights, amounts in blocks:
        sel = ask[q]
        j = q[sel]
        gate = expit((context[j] @ e[:split])[:, None] + lookup[t])
        shift = 3 * b[-5:][service[j]] / 1000
        low = base[j, None] + shift[:, None] * amounts[:, sel]
        prob = ndtr(low) * (1 - gate) + ndtr(low + 3 * gap[0]) * gate

        def stack(z):
            raw, adj, rev = z
            return np.stack([raw, raw + adj, adj, rev])

        den = stack(weights[:, sel].sum(2))
        num = stack((weights[:, sel] * prob).sum(2))
        assert np.all(den[0] > 0)
        out[:, j] = np.divide(num, den, out=np.tile(num[0] / den[0], (4, 1)), where=den > 0)
    assert np.isfinite(out[:, ask]).all()
    return out[:, ask]


def panel(args, inputs, f, ref):
    x, y, g, ids = args
    rows, pay, arrays, design = inputs
    full = np.flatnonzero(pay < len(y))
    count = int(f.max()) + 1
    if count == 6:
        shift, bill = ss.extras(*args, f)
        with np.load(cv.OUT / "replay.npz") as z:
            origin = ss.assemble(z, z["bases"][1], z["price"][1], shift, bill)[2]
    else:
        with np.load(tw.OUT / "replay.npz") as z:
            origin, bill = z["neighbors"], z["bill_estimate"]
    pred = np.full((4, len(rows)), np.nan)
    for k in range(count):
        t = full[f[pay[full]] != k]
        ask = f[rows] == k
        assert not np.intersect1d(g[pay[t]], g[: len(y)][f == k]).size
        params = lin.coefficients(t, EMPTY, arrays, y[pay[t]], EMPTY, "separate")
        pred[:, ask] = integrate(design, arrays, params, ask)
    np.testing.assert_allclose(pred[0], bill[rows], atol=1.0e-10, rtol=0)
    old = np.where(np.isfinite(bill), 0.75 * origin + 0.25 * bill, origin)
    np.testing.assert_allclose(old, ref, atol=1.0e-10, rtol=0)
    cv.equal(old >= 0.5, ref >= 0.5)
    out = np.tile(old, (3, 1))
    out[:, rows] = 0.75 * origin[rows] + 0.25 * pred[1:]
    print(count, ((out >= 0.5) == y).sum(1), flush=True)
    return (ref, out), (pred[0], pred[1:])


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    f, final, _, hashes = sc.inputs(y, g, ids)
    inputs = material(x, g, ids, len(y))
    rows = inputs[0]
    coverage = np.hstack([w.sum(2) for _, _, w, _ in inputs[-1][-1]])
    panels, native = zip(
        *(panel(args, inputs, f % m, r) for m, r in zip((6, 12), final[1:], strict=True)), strict=True
    )
    stats, ok = ct.summarize(y, g, final, panels, np.isin(np.arange(len(y)), rows), NAMES)
    raw, _ = cv.up.sleep_propensity.assess(y[rows], g[rows], native, NAMES)
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        rows=len(rows),
        outside_raw_aligned_reversed=(coverage == 0).sum(1).tolist(),
        native=raw,
        results=stats,
        advance=bool(ok and min(raw["mix"][v][0] for v in ("net", "log_gain")) > 0),
        limits="Development labels are reused across splits. The adjusted donor retains the original price-state lookup, and the missing charge itself is unobserved.",
    )
    (cv.REPORT / "aligned_transfer.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
