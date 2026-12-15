"""Check split-deck assignment among Earth parties with both payers and nonpayers."""

import json
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.local_d15 import stage_calibration as sc
from experiments.local_d15.stage_calibration import cv
from experiments.earth_d14.worker import FEES

NAMES = ("allocation", "all_g", "same", "exception")
SIZES = (10, 50, 100)


def layout(x, g, n):
    size = np.bincount(g)[g]
    known = x.Deck.groupby(g).count().reindex(g).to_numpy() == size
    earth = x.HomePlanet.groupby(g).transform("first").eq("Earth").fillna(False).to_numpy(bool)
    group = known & earth & (size > 1)
    deck = x.Deck.eq("G").fillna(False).to_numpy(bool)
    amounts = x[FEES].to_numpy(float)
    total = np.nansum(amounts, axis=1)
    paid = total > 0
    complete = np.isfinite(amounts).all(1)
    payers = np.bincount(g, weights=paid)[g]
    mixed = group & (payers > 0) & (payers < size)
    same = x.Deck.groupby(g).transform("nunique").to_numpy() == 1
    all_g = np.bincount(g, weights=deck)[g] == size
    unpaid = group & ~paid
    cv.equal(
        [len(np.unique(g[group])), unpaid.sum(), (unpaid & ~same).sum(), (unpaid & ~deck).sum()],
        [748, 1140, 561, 41],
    )
    assert np.all(deck[unpaid & ~same]) and np.all(same[group & (payers == 0)])
    valid = mixed & (np.bincount(g, weights=paid & ~complete)[g] == 0)
    single = earth & known & (size == 1) & paid & complete
    use = valid & ~paid
    ref = np.flatnonzero(single)
    query = np.flatnonzero(valid & paid)
    assert not np.intersect1d(g[query], g[ref]).size
    gap = abs(total[ref][None, :] - total[query, None])
    cuts = np.partition(gap, np.subtract(SIZES, 1), axis=1)[:, np.subtract(SIZES, 1)]
    prob = np.ones(len(g))
    estimates = []
    orders = np.unique(g[valid])
    for threshold in cuts.T:
        near = gap <= threshold[:, None]
        prob[query] = near[:, deck[ref]].sum(1) / near.sum(1)
        per = np.ones(g.max() + 1)
        np.multiply.at(per, g, prob)
        estimates.append(per)
    combined = np.mean(estimates, axis=0)[g]
    features = np.stack([(all_g.astype(float) - combined) * use, all_g & use, same & use, unpaid & ~deck])
    stats = dict(
        solo=len(ref),
        party=len(orders),
        mixed=len(np.unique(g[mixed])),
        observed=int(len(np.unique(g[valid & all_g]))),
        expected=np.array(estimates)[:, orders].sum(1).round(3).tolist(),
        unpaid_cross=int((unpaid & ~same).sum()),
        all_unpaid_orders=int(len(np.unique(g[group & (payers == 0)]))),
        rows={
            k: [int(part[:n].sum()), int(part[n:].sum())]
            for k, part in {"mixed": use, "exception": unpaid & ~deck}.items()
        },
    )
    return [np.broadcast_to(a[:n, None], (3, n, 1)) for a in features], stats


def run():
    x, y, g, ids = cv.b.load_manifest()
    assert "Transported" not in x
    designs, info = layout(x, g, len(y))
    print(info)
    fold, final, _, _ = sc.inputs(y, g, ids)
    results, details = zip(*(sc.predict(y, g, fold, final, designs, k) for k in (6, 12)), strict=True)
    stats, ok = cv.up.sleep_propensity.assess(y, g, results, NAMES)
    common = ~((final[1:] >= 0.5) == y).any(0)
    for j, name in enumerate(NAMES):
        yhat = np.stack([pred[j] for _, pred in results]) >= 0.5
        diff = (yhat == y).astype(int) - ((final[1:] >= 0.5) == y)
        assert not diff[designs[j][1:, :, 0] == 0].any()
        stats[name].update(net_by_size=diff.sum(1).tolist(), common_fixed=diff[:, common].sum(1).tolist())
        print(name, stats[name]["net_by_size"])
    report = dict(
        protocol="a3b7ea12",
        splits=[6, 12],
        layout=info,
        neighbors=SIZES,
        results=stats,
        retain=bool(ok and min(stats["allocation"]["net_by_size"]) > 0),
        beta=[[a["weights"][0] for a in rows] for rows in details],
        limits="Layout uses visible features only. Solo neighbors never share a booking with a payer in the evaluated parties. Calibration excludes the query orders. Earlier work has used these same outcomes.",
    )
    (cv.REPORT / "earth_parties.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
