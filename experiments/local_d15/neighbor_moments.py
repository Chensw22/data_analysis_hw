"""Cross the cabin roster with the population used for centering and scaling."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import partial_charge as pc, restored_neighbors as rn
from experiments.local_d15.linear_location import cv

NAMES = ("roster", "moments", "both")


def sums(pos, side, pool, value, q, radii):
    # A booking occupies at most one cabin on a given deck. Exclude zero distance.
    out = np.zeros((len(radii), len(q)))
    for s in ("P", "S"):
        j = np.flatnonzero(pool & (side == s))
        ask = side[q] == s
        t = pos[q[ask]]
        v = np.bincount(pos[j], weights=value[j])
        prefix = np.r_[0.0, v.cumsum()]
        lo = np.maximum(0, t - radii[:, None])
        hi = np.minimum(len(v), t + radii[:, None] + 1)
        out[:, ask] = prefix[hi] - prefix[lo] - v[t]
    return out


def fields(x, g, ids, cell):
    fixed, exact = rn.recover(x, ids)
    reg = x.Deck.notna().to_numpy()
    old, new = (rn.material(frame, g, cell, reg) for frame in (x, fixed))
    deck, side, position, _, vr, bal = rn.nearby_services.inputs(fixed, g)
    pos = np.nan_to_num(position, nan=-1).astype(int)
    single = np.bincount(g)[g] == 1
    for j, (level, value) in enumerate(
        zip("GFGFF", (single.astype(float), np.ones(len(g)), vr, vr, bal), strict=True)
    ):
        pool = deck == level
        cv.equal(pool & ~reg, pool & exact)
        q = np.flatnonzero(reg & pool & (cell == (4 if level == "G" else 0)) & (single == (j < 2)))
        radius = np.arange(1, len(old[j]) + 1)
        z = np.zeros((4, len(radius), len(g)))
        for moment, group in enumerate((pool & reg, pool)):
            centered = value if j == 1 else value - value[group].mean()
            both = np.stack([sums(pos, side, donors, centered, q, radius) for donors in (pool & reg, pool)])
            ref = both[moment]
            scaled = ((both - ref.mean(1, keepdims=True)) / ref.std(1, keepdims=True)).clip(-2, 2)
            z[2 * moment : 2 * moment + 2][:, :, q] = scaled
            if not moment:
                local = abs(both[1] - both[0]) > 1e-10
        np.testing.assert_allclose(z[0], old[j], atol=1e-10, rtol=0)
        np.testing.assert_allclose(z[3], new[j], atol=1e-10, rtol=0)
        active = np.zeros_like(old[j], bool)
        active[:, q] = local
        yield z, active
    for k in (5, 6):
        yield np.stack([old[k], new[k], old[k], new[k]]), old[k] != new[k]


def shifts(features, t, q, labels, teacher):
    delta = np.zeros((3, len(q)))
    active = np.zeros(len(q), bool)
    for (z, changed), ridge in zip(features, rn.RIDGE, strict=True):
        v = z[0][:, t]
        a = v @ (labels - teacher)
        d = ridge + v**2 @ (teacher * (1 - teacher))
        j = int(np.argmax(a * a / d))
        delta += a[j] / d[j] * (z[1:, j][:, q] - z[0, j, q])
        active |= changed[j, q]
    np.testing.assert_allclose(delta[0, ~active], 0, atol=1e-11)
    np.testing.assert_allclose(delta[1, ~active], delta[2, ~active], atol=1e-11)
    return delta, active


def run():
    x, y, g, ids, base = cv.at.inputs()
    n = len(y)
    cell = cv.at.profiles(x, g)[0]
    features = list(fields(x, g, ids, cell))
    data, bank, rows, service = pc.inputs(x, g)
    rows = rows[rows < n]
    _, _, bills, unsupported = pc.forecasts(x, g, ids, y, base, data, bank, rows, service)
    assert unsupported == 0
    weight = np.where(np.isin(np.arange(n), np.r_[bank, rows]), 0.75, 1.0)
    pooled = cv.up.pooled_states.design(x, g)
    digest = cv.up.ar.tables(x, g)[1]
    archived = json.loads((cv.REPORT / "combined_neighbors.json").read_text())
    parts = []
    details = {}
    for index, ((name, f, p), (old, b)) in enumerate(zip(rn.panels(y, g, ids, base), bills, strict=True)):
        cv.equal(old, p)
        food, ranked, raw, price = rn.bs.price_parts(name, f, x, y, g, ids, cell, digest, pooled)
        delta = np.full((3, n), np.nan)
        active = np.zeros(n, bool)
        key = "new" if name == "sixfold" else name
        for k, (t, q, teacher) in enumerate(rn.signed_tariff.teachers(key, x, y, g, ids, f)):
            cv.equal(t, np.flatnonzero(f != k))
            cv.equal(q, np.flatnonzero(f == k))
            assert not np.intersect1d(g[t], g[q]).size
            delta[:, q], active[q] = shifts(features, t, q, y[t], teacher)
        after = np.stack(
            [cv.upgrade(dict(ranked=ranked, food_density=expit(logit(food) + v)), raw, price) for v in delta]
        )
        out = b[0] + weight * (after - p)
        assert ((out > 0) & (out < 1)).all()
        cv.equal(((out[2] >= 0.5) == y).sum(), archived["correct"][-1][index])
        gain = ((out >= 0.5) == y).astype(int) - ((b[0] >= 0.5) == y)
        ll = np.log(np.where(y, out / b[0], (1 - out) / (1 - b[0])))
        assert not gain[0, ~active].any()
        details[name] = dict(
            local_changes=int(active.sum()),
            net=gain.sum(1).tolist(),
            net_local=gain[:, active].sum(1).tolist(),
            net_other=gain[:, ~active].sum(1).tolist(),
            log_local=ll[:, active].sum(1).round(5).tolist(),
            log_other=ll[:, ~active].sum(1).round(5).tolist(),
        )
        parts.append((b[0], out))
        print(name, details[name], flush=True)
    score = cv.up.sleep_propensity.assess
    blocks = np.unique(g[:n], return_inverse=True)[1] // 128
    prev, ok = score(y, g, parts[:-1], NAMES)
    last, _ = score(y, g, parts[-1:], NAMES)
    assert prev["both"] == {k: archived["paired"]["previous"]["orders"]["increment"][k] for k in prev["both"]}
    passed = ok and all(last["roster"][s][0] > 0 for s in ("net", "log_gain"))
    result = dict(
        protocol="fbc95099",
        methods=NAMES,
        details=details,
        order=["mean", "lower", "upper"],
        previous=prev,
        sixfold=last,
        blocks128=dict(
            previous=score(y, blocks, parts[:-1], NAMES)[0], sixfold=score(y, blocks, parts[-1:], NAMES)[0]
        ),
        advance=bool(passed),
        limits="Local change means a change to any raw term at its selected radius under the original centering. All panels reuse development outcomes.",
    )
    (cv.REPORT / "neighbor_moments.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
