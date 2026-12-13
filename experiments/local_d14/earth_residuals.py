"""Three disjoint, order-held residual corrections for the Earth partitions."""

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import age_band, companion_sleep, itinerary, missing_share, nearby_services
from experiments.local_d14.missing_share import PANELS, save
from experiments.local_d14.roster_contrasts import (
    CACHE,
    FEES,
    align,
    combine,
    compare,
    evaluate,
    last_names,
    odds,
    profiles,
    score,
    sha256,
    signals,
    single,
)

SOURCE = CACHE / "missing_share.npz"
NAMES = ("pair", "solo", "paid")


def load():
    x, y, g, ids, refs, hard, blocks = missing_share.load()
    with np.load(SOURCE) as z:
        for k, v in dict(ids=ids, group=g, y=y).items():
            np.testing.assert_array_equal(z[k], v)
        for k in PANELS:
            refs[k] = z["chosen" if k == "mixed" else k]
            hard &= (refs[k][: len(y)] >= 0.5) != y
    assert hard.sum() == 757
    return x, y, g, ids, refs, hard, blocks


def populations(x, g, cell):
    zero = cell == 4
    deck = x.Deck.fillna("?").to_numpy()
    sleep = x.CryoSleep.eq("True").fillna(False).to_numpy(bool)
    age = x.Age.to_numpy(float)
    route = x.Destination.fillna("missing").to_numpy()
    two = zero & (np.bincount(g, weights=zero)[g] == 2)
    older = np.bincount(g, weights=zero & sleep & (age >= 13))[g] > 0
    solo = zero & (deck == "G") & (x.BookingSize.to_numpy() == 1)
    bill = x[FEES].to_numpy(float)
    paid = (cell < 2) & np.isin(deck, ["F", "G"]) & np.isfinite(bill.sum(1))
    masks = np.array(
        [
            two & (sleep | older),
            solo & np.isin(route, ["PSO J318.5-22", "55 Cancri e"]),
            paid & (bill[:, [0, 3, 4]].sum(1) > bill[:, [1, 2]].sum(1)),
        ]
    )
    assert masks.sum(0).max() == 1
    return masks, two, solo, paid


def recalibrate(x, g, ids, cell, y, blocks):
    # Only the five previous corrections that can affect these pairs.
    fields = np.array(
        [
            itinerary.itinerary_features(x, g)[3]["route_count"],
            last_names(ids, g, cell)[0],
            companion_sleep.feature(*companion_sleep.design(x, ids, g)[1:]),
        ]
    )
    intervals = age_band.intervals()
    bands = np.c_[intervals, np.zeros(len(intervals))][:, age_band.age_codes(x, g)]
    neighbors = nearby_services.design(nearby_services.inputs(x, g))[:1]
    revised = []
    for tag, t, q, d, w in blocks:
        assert not np.intersect1d(g[t], g[q]).size
        z = fields[:, t]
        slopes = (z @ d) / (np.array([8, 16, 16]) + z**2 @ w)
        a = bands[:, t]
        grad = a @ d
        b = grad / (16 + a @ w)
        j = np.argmax(grad * b)
        near = nearby_services.choose(neighbors, t, t, d, w, 8)[0].sum(0)
        p = expit(odds(y[t] - d) + slopes @ z + b[j] * a[j] + near)
        revised.append((tag, t, q, y[t] - p, p * (1 - p)))
    return revised


def alone(x, pool, mask, blocks, n, width=225, omit=None):
    pos = x.CabinNumber.to_numpy(float)
    age = x.Age.fillna(28).to_numpy(float)
    side = x.Side.fillna("?").to_numpy()
    route = x.Destination.fillna("missing").to_numpy()
    out = {}
    for tag, t, q, d, w in blocks:
        active = pool[t]
        a, h = t[active], q[mask[q]]
        train = np.exp(-0.5 * ((pos[a, None] - pos[a]) / width) ** 2)
        k = np.exp(-0.5 * ((pos[h, None] - pos[a]) / width) ** 2)
        k -= k.mean(1)[:, None] + train.mean(0)[None, :] - train.mean()
        if omit != "age":
            z = (age - age[a].mean()) / age[a].std()
            k *= z[h, None] * z[a]
        for key, values in (("side", side), ("route", route)):
            if omit != key:
                k *= np.where(values[h, None] == values[a], 1.0, -1.0)
        v = out.setdefault(tag, np.full(len(x), np.nan))
        v[q] = 0
        v[h] = (k @ d[active]) / (16 + k**2 @ w[active])
    return align(out, n), out["full"][n:]


def spending(x, pool, mask, blocks, n, codes=(2, 0, 0, -1, -1)):
    fees = x[FEES].fillna(0).to_numpy(float)
    amounts = np.sort(fees, axis=1)[:, ::-1]
    ties = amounts[:, :, None] == fees[:, None, :]
    scores = (ties @ np.asarray(codes, float)) / ties.sum(2)

    def contrast(i):
        return (scores[:, i] - scores[:, i:].mean(1)) * (amounts[:, i] - amounts[:, i + 1 :].mean(1))

    fields = np.array([contrast(0) / 1000, contrast(2) / np.maximum(fees.sum(1), 1)])
    out = {}
    for tag, t, q, d, w in blocks:
        scale = np.sqrt(np.mean(fields[:, t[pool[t]]] ** 2, axis=1))
        z = np.clip(fields / scale[:, None], -2, 2) * mask
        beta = (z[:, t] @ d) / (16 + z[:, t] ** 2 @ w)
        out.setdefault(tag, np.full(z.shape, np.nan))[:, q] = beta[:, None] * z[:, q]
    return align(out, n), out["full"][:, n:]


def run():
    x, y, g, ids, refs, hard, blocks = load()
    n = len(y)
    cell = profiles(x, g)[0]
    masks, two, pool, paid = populations(x, g, cell)
    revised = recalibrate(x, g, ids, cell, y, blocks)
    pair = signals(masks[0], revised, n, 16)
    solo = alone(x, pool, masks[1], blocks, n)
    bills = spending(x, paid, masks[2], blocks, n)

    def sum_ranks(v):
        return combine(single(v, 0), single(v, 1), np.add)

    parts = [pair, solo, sum_ranks(bills)]
    main = combine(combine(pair, solo, np.add), parts[2], np.add)
    for mask, part in zip(masks, parts, strict=True):
        assert not np.any(part[1][~mask[n:]])
        for key, d in part[0].items():
            assert not np.any(d[np.isfinite(d) & ~mask[:n]])
    rows = evaluate(y, g, refs, hard, main)
    still = hard.copy()
    for k in PANELS:
        still &= (odds(refs[k][:n]) + main[0][k] >= 0) != y
    for tag, k in [("fresh", "aligned"), ("third", "third"), ("block", "block"), ("repeat", "repeat")]:
        rows[k]["by_fold"] = [
            compare(y, refs[k], main[0][k], q)["net"] for name, _, q, _, _ in blocks if tag == name
        ]
        assert sum(rows[k]["by_fold"]) == rows[k]["net"]
    controls = dict(
        pair_raw=signals(masks[0], blocks, n, 16),
        pair_all=signals(two, revised, n, 16),
        rank_one=single(bills, 0),
        rank_three=single(bills, 1),
    )
    for k, codes in [("spa", (-1, 0, 0, 2, -1)), ("vr", (-1, 0, 0, -1, 2))]:
        controls[k] = sum_ranks(spending(x, paid, masks[2], blocks, n, codes))
    for k in ("age", "side", "route"):
        controls["without_" + k] = alone(x, pool, masks[1], blocks, n, omit=k)
    for width in (150, 300):
        controls[f"width_{width}"] = alone(x, pool, masks[1], blocks, n, width=width)
    controls["all_routes"] = alone(x, pool, pool, blocks, n)
    report = dict(
        method="Recalculate residuals on training orders for a pair of zero spenders. Fit a centered cabin kernel interacting with age, side and destination for solo G travelers. Contrast the largest and third largest charges for complete personal-heavy F/G bills. The three scopes are disjoint.",
        limits="Adaptive screening of household definitions, kernels and service contrasts. All five panels reuse labeled passengers. Bootstrap intervals ignore selection. Legacy omits 161 passengers.",
        source_sha256=sha256(SOURCE),
        prior_common=int(hard.sum()),
        still_wrong=int(still.sum()),
        components={
            k: dict(train=int(m[:n].sum()), test=int(m[n:].sum()), validation=score(y, refs, p))
            for k, m, p in zip(NAMES, masks, parts, strict=True)
        },
        score_fields=["net", "log_gain"],
        controls={k: score(y, refs, p) for k, p in controls.items()},
        validation=rows,
    )
    save("earth_residuals", ids, y, g, refs, masks.any(0), main, report, keys=PANELS)
    print(report["test"], report["still_wrong"], score(y, refs, main))


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
