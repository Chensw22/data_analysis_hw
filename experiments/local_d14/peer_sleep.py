"""Explore whether cryosleep among companions informs paying passengers from other planets."""

from itertools import combinations
import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.earth_d14.worker import split, load_manifest, FEES
from experiments.fmixed_d14.run import inner_teacher
from experiments.local_d14.complete import CACHE, stats
from experiments.local_d14.evaluate import ART, REPORT, odds, compare
from experiments.local_d14.small_charges import export
from experiments.roster_cells_d14.worker import profiles
from experiments.solo_zones_d14.affinity import inputs
from experiments.zone_d14.assess import paired

PAIR = (1, 2)


def design(x, g):
    cell, _ = profiles(x, g)
    size = x.BookingSize.to_numpy()
    paid = x[FEES].gt(0).any(axis=1).to_numpy()
    use = np.isin(cell, [2, 3]) & (size > 1)
    sleeping = x.CryoSleep.eq("True").to_numpy(bool, na_value=False)
    assert not np.any(paid & sleeping)
    counts = np.bincount(g, weights=paid)[g].astype(int)
    peer = np.bincount(g, weights=sleeping)[g] > 0
    # All payers in a given booking must carry the same code.
    rows = np.flatnonzero(use)
    _, head, index = np.unique(g[rows], return_index=True, return_inverse=True)
    first = rows[head]
    fields = np.c_[cell, size, counts, peer]
    np.testing.assert_array_equal(fields[first][index], fields[rows])
    return rows, first, index, fields


def fit_blocks(x, g, y, rows):
    demo = np.c_[inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)]
    result = {}
    for key, count in (("fresh", 4), ("alt", 5), ("fold", 5), ("full", 1)):
        blocks = []
        for k in range(count):
            t, q = split(key + str(k) if key != "full" else key)
            assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
            p = inner_teacher(demo, g, y, t)
            target = np.flatnonzero(np.isin(rows, t))
            ask = np.flatnonzero(np.isin(rows, q))
            i = rows[target]
            weight = 4 * p[i] * (1 - p[i])
            blocks.append((target, ask, weight * (y[i] - p[i]), weight**3 / 4))
        result[key] = blocks
    return result


def slopes(mask, blocks):
    out = np.zeros(mask.shape)
    coefs = []
    for t, q, grad, curv in blocks:
        indicator = mask[:, t].astype(float)
        b = (indicator @ grad) / (10 + indicator @ curv)
        out[:, q] = mask[:, q] * b[:, None]
        coefs.append(b[0].item())
    return out, coefs


def permutations(first, index, fields):
    cell, size, payers, peer = fields[first].T
    rng = np.random.default_rng(20261214)
    z = np.tile(peer.astype(bool), (1000, 1))
    # Preserve all passenger features except the companion indicator,
    # held constant across payers and stratified on the opportunity to sleep.
    _, strata = np.unique(np.c_[cell, size, payers], axis=0, return_inverse=True)
    for group in np.unique(strata):
        i = np.flatnonzero(strata == group)
        if np.unique(peer[i]).size > 1:
            z[1:, i] = rng.permuted(z[1:, i], axis=1)
    return 2 * (cell[index] - 2).astype(np.int8) + z[:, index]


def counts(y, p, rows, b):
    ix = rows < len(y)
    a = rows[ix]
    eta = odds(p[a])
    sign = 1 - 2 * y[a]
    after = eta + 4 * p[a] * (1 - p[a]) * b[:, ix]
    gain = ((after >= 0) == y[a]).sum(axis=1) - ((eta >= 0) == y[a]).sum()
    ll = np.logaddexp(0, sign * eta).sum() - np.logaddexp(0, sign * after).sum(axis=1)
    return np.c_[gain, np.round(ll, 6)]


def actual(y, g, rows, p, b):
    n = len(y)
    shift = np.zeros(len(p))
    shift[rows] = 4 * p[rows] * (1 - p[rows]) * b
    pred = expit(odds(p) + shift)
    result = stats(y, g, p, pred)
    result["orders"] = paired(g, y, p[:n], shift[:n])
    result["fresh_by_fold"] = [compare(y, p, shift, split(f"fresh{k}")[1])["net"] for k in range(4)]
    return pred, result


def run():
    x, y, g, ids = load_manifest()
    n = len(y)
    rows, first, index, fields = design(x, g)
    with np.load(CACHE / "charges_sleep.npz") as z:
        for key, values in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[key], values)
        p, a = z["chosen"], z["aligned"]
        np.testing.assert_allclose(p[n:], a[n:], atol=1e-12, rtol=0)
    with np.load(ART / "local_d14/reference.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        old = z["primary"]
    blocks = fit_blocks(x, g, y, rows)
    codes = permutations(first, index, fields)
    active = np.isin(codes[0], PAIR)
    report = dict(
        scope="Non-Earth payer bookings with companions, grouped by Mars route vs remaining origins, then no known sleeper vs at least one known sleeper. Ordered cells 0,1,2,3. The exploratory shared coefficient uses cells 1 and 2.",
        method="In each outer training set, train three inner group-disjoint CatBoost models. One penalized Newton step on their out-of-booking residuals with covariate 4p(1-p) and ridge 10. Apply the coefficient to the incumbent using its own 4p(1-p). No training on mixed predictions. Use fresh and alt coefficient mean on mixed, fresh only on aligned. Test uses the same full training fit.",
        caveat="Exploratory selection. 999 permutations of the sleeper flag by whole booking within origin group, booking size and payer count. Family control maximizes over all six two-cell subsets in each permutation. Neither comparison accounts for prior model selection.",
        rows_by_group=np.bincount(codes[0, rows < n]).tolist(),
        test_by_group=np.bincount(codes[0, rows >= n]).tolist(),
        bookings=int(len(first)),
        active=int(np.sum(active & (rows < n))),
        test_active=int(np.sum(active & (rows >= n))),
        subsets={},
    )
    collection = {}
    models = {}
    for pair in combinations(range(4), 2):
        mask = np.isin(codes, pair)
        fresh, b4 = slopes(mask, blocks["fresh"])
        alt, b5 = slopes(mask, blocks["alt"])
        values = dict(mixed=counts(y, p, rows, (fresh + alt) / 2), aligned=counts(y, a, rows, fresh))
        collection[pair] = values
        report["subsets"][str(pair)] = {k: v[0].tolist() for k, v in values.items()}
        if pair == PAIR:
            full, coef = slopes(mask[:1], blocks["full"])
            hist, _ = slopes(mask[:1], blocks["fold"])
            report["coefficients"] = dict(fresh=b4, alt=b5, full=coef[0])
            report["results"] = {}
            for name, base, shift in (
                ("mixed", p, (fresh[0] + alt[0]) / 2),
                ("aligned", a, fresh[0]),
                ("fresh_only", p, fresh[0]),
                ("alt_only", p, alt[0]),
            ):
                models[name], result = actual(y, g, rows, base, shift + full[0])
                report["results"][name] = result
            b = hist[0] + full[0]
            v = np.zeros(len(ids))
            v[rows] = 4 * old[rows] * (1 - old[rows]) * b
            report["historical"] = compare(y, old, v, np.flatnonzero(np.isfinite(old[:n])))
            report["historical"]["test_delta"] = int(((odds(old[n:]) + v[n:] >= 0) != (old[n:] >= 0.5)).sum())
    # Can a zero-spend companion explain the pattern without CryoSleep?
    cell, size, payers, asleep = fields[rows].T
    no_charge = size - payers
    report["opportunity_controls"] = {}
    for name, indicator in dict(
        has_unbilled=no_charge > 0,
        two_unbilled=no_charge >= 2,
        unbilled_share=no_charge / (size - 1),
        only_payer=payers == 1,
        mars_with_sleeper=(cell == 2) & (asleep == 1),
        other_without_sleeper=(cell == 3) & (asleep == 0),
    ).items():
        if name in ("mars_with_sleeper", "other_without_sleeper"):
            xmask = indicator[None, :]
        else:
            xmask = np.where(cell == 2, indicator, 1.0 - indicator)[None, :]
        f = slopes(xmask, blocks["fresh"])[0]
        v = slopes(xmask, blocks["alt"])[0]
        report["opportunity_controls"][name] = dict(
            mixed=counts(y, p, rows, (f + v) / 2)[0].tolist(), aligned=counts(y, a, rows, f)[0].tolist()
        )
    print(report["subsets"])
    for k in ("mixed", "aligned"):
        val = collection[PAIR][k]
        family = np.maximum.reduce([v[k] for v in collection.values()])
        r = report["results"][k]
        assert r["net"] == val[0, 0] and abs(r["log_gain"] - val[0, 1]) < 0.001
        r["placebo_net_and_log_gain"] = np.mean(val >= val[0], axis=0).tolist()
        r["any_pair_at_least_observed"] = np.mean(family >= val[0], axis=0).tolist()
        print(k, r)
    np.testing.assert_array_equal(models["mixed"][n:] >= 0.5, models["aligned"][n:] >= 0.5)
    report["export"] = export("peer_sleep", ids[n:], models["mixed"][n:], old[n:] >= 0.5)
    print(report["historical"], report["export"])
    np.savez_compressed(
        CACHE / "peer_sleep.npz", ids=ids, group=g, y=y, chosen=models["mixed"], aligned=models["aligned"]
    )
    (REPORT / "peer_sleep.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
