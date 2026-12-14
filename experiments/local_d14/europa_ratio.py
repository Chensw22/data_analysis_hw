"""Check the signed log-ratio peak on Europa retail bills and account for nearby peak selection."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import bill_ratios, booking3, extra_transfer, narrow_amount
from experiments.local_d14.roster_contrasts import FEES, REPORT

PEAK = 0.125
SEED = 20270123
ARMS = ("main", "training_only", "nearby")
GROUPS = ("retail", "service", "food_above_mall", "mall_above_food")


def contrast(g, bill, pool, peak, bank=None):
    low, high = bill_ratios.counts(g, bill, pool, [-peak, peak], ref=bank)
    return np.log1p(low) - np.log1p(high)


def controls(g, fee, bill, pool, service, y, p):
    n = len(y)
    masks = np.array([~service, service, fee[:, 1] > fee[:, 2], fee[:, 1] < fee[:, 2]])
    ix = np.flatnonzero(pool[:n])
    orders, code = np.unique(g[ix], return_inverse=True)
    grid = PEAK + np.arange(-32, 33) / 1000
    fields = np.array([contrast(g, bill, pool, d)[ix] for d in grid])
    z = (masks[:, None, ix] * fields).reshape(-1, len(ix))
    weight = p[ix] * (1 - p[ix])
    # Use a fixed denominator in every sign rotation, and one sign per booking.
    scaled = z / np.sqrt((z * z) @ weight)[:, None]
    effect = scaled * (y[ix] - p[ix])
    a = np.zeros((len(orders), len(z)))
    np.add.at(a, code, effect.T)
    stat = a.sum(0)
    np.testing.assert_allclose(stat, scaled @ (y[ix] - p[ix]), atol=1e-12)
    rng = np.random.default_rng(SEED)
    null = rng.choice([-1.0, 1.0], (999, len(a))) @ a
    primary = 32
    observed = abs(stat[primary])

    def rank(samples):
        return (1 + int(np.sum(samples >= observed))) / (len(samples) + 1)

    return dict(
        seed=SEED,
        orders=len(orders),
        primary=float(stat[primary]),
        offsets=grid.round(6).tolist(),
        statistics={
            k: v.round(5).tolist() for k, v in zip(GROUPS, stat.reshape(len(masks), -1), strict=True)
        },
        other_offsets_at_least_as_large=int((abs(stat[: len(grid)]) >= observed).sum() - 1),
        unadjusted=rank(abs(null[:, primary])),
        reselect_offset=rank(abs(null[:, : len(grid)]).max(1)),
        reselect_offset_group=rank(abs(null).max(1)),
        strongest_abs_across_groups=float(abs(stat).max()),
    )


def run():
    x, y, g, ids = booking3.load_manifest()
    assert "Transported" not in x
    fee = x[FEES].to_numpy(float)
    bill = fee.sum(1) + 0.5 * (fee > 0).sum(1)
    pool = x.HomePlanet.eq("Europa").fillna(False).to_numpy(bool) & (bill > 0)
    service = fee[:, [0, 3, 4]].sum(1) > fee[:, 1:3].sum(1)
    active = pool & ~service
    n = len(y)
    base = extra_transfer.source("new", x, y, g, ids)[2][-1]
    tests = controls(g, fee, bill, pool, service, y, base)
    print({k: v for k, v in tests.items() if not isinstance(v, (list, dict))}, flush=True)
    main = contrast(g, bill, pool, PEAK)
    nearby = contrast(g, bill, pool, 0.12496)

    def predict(t, q, labels, teacher):
        bank = np.zeros(len(g), bool)
        bank[t] = True
        restricted = contrast(g, bill, pool, PEAK, bank)
        return [
            narrow_amount.fit((d[:, None], None), active, t, labels, teacher, q, False)
            for d in (main, restricted, nearby)
        ]

    r = dict(
        protocol="de4a8cb1",
        reference="59849904",
        arms=ARMS,
        limits="Peak and group screened on reused labels. Sign rotations cover only the local peak and group search.",
        controls=tests,
        train_nonzero=int(np.sum(active[:n] & (main[:n] != 0))),
        panels=narrow_amount.evaluate(x, y, g, ids, active, ARMS, predict),
    )
    (REPORT / "europa_ratio.json").write_text(json.dumps(r, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
