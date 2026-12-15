"""Nested test of information about a sleeping passenger from a companion's fare."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import route_blend as rb, stage_calibration as sc, panel_overlap as po
from experiments.local_d15.linear_location import dr, FEES, cv

PROTOCOL = "f5945619"
NAMES = ("interaction", "no_age", "before", "after", "same_deck", "larger_parties")
SEED = 20270313


def features(x, g, ids, n):
    assert "Transported" not in x and "Name" not in x
    meta = json.loads((dr.REPORT / "deck_regional.json").read_text())
    assert dr.sha256(dr.PATH) == meta["sha256"]
    with np.load(dr.PATH) as z:
        cv.equal(ids, z["ids"])
        prior, posterior = z["columns"].T ** 2
    size = np.bincount(g)[g]
    earth = x.HomePlanet.groupby(g).transform("first").eq("Earth").fillna(False).to_numpy(bool)
    asleep = x.CryoSleep.eq("True").fillna(False).to_numpy(bool)
    age = x.Age.to_numpy(float)
    young = age < 25
    direction = np.where(young, 1.0, -1.0)
    deck = x.Deck.fillna("?").to_numpy()
    target = earth & asleep & (age >= 13) & (deck == "G") & (x[FEES].sum(axis=1).to_numpy() == 0)
    paid = np.isfinite(posterior)
    cross = paid & np.isin(deck, ["E", "F"])
    same = paid & (deck == "G")

    def average(mask, v):
        count = np.bincount(g, weights=mask)
        sums = np.bincount(g, weights=np.where(mask, v, 0.0))
        return (sums / np.maximum(1, count))[g]

    delta = posterior - prior
    all_cross = target & (np.bincount(g, weights=cross)[g] > 0)
    pair = all_cross & (size == 2)
    both = target & (size == 2) & (np.bincount(g, weights=same)[g] > 0)
    before, after = [average(cross, v) for v in (prior, posterior)]
    change = after - before
    var = [
        direction * change,
        change,
        direction * before,
        direction * after,
        direction * average(same, delta),
        direction * change,
    ]
    data = []
    summary = {}
    dev = np.arange(len(g)) < n
    for name, col, use in zip(NAMES, var, [pair] * 4 + [both, all_cross], strict=True):
        rms = np.sqrt(np.mean(col[use] ** 2))
        vector = np.where(use, col / rms, 0.0)
        data.append(np.broadcast_to(vector[:n, None], (3, n, 1)))
        summary[name] = dict(train=int((dev & use).sum()), test=int((~dev & use).sum()), rms=float(rms))
    rows = np.flatnonzero(dev & pair)
    assert len(rows) == len(np.unique(g[rows])) == 40 and (pair & ~dev).sum() == 34
    partner = np.flatnonzero(cross & np.isin(g, g[rows]))
    cv.equal(g[partner], g[rows])
    np.testing.assert_allclose(change[rows], delta[partner], atol=1e-14, rtol=0)
    strata = 2 * young[rows].astype(int) + (deck[partner] == "F")
    return data, summary, rows, strata


def permutation(y, f, base, rows, strata, signal, pairs):
    # Vectorized Newton updates for a single penalized coefficient per split.
    rng = np.random.default_rng(SEED)
    trials = np.tile(signal, (1000, 1))
    for key in np.unique(strata):
        where = np.flatnonzero(strata == key)
        trials[1:, where] = rng.permuted(trials[1:, where], axis=1)
    logits = logit(base[:, rows])
    stats = np.zeros((len(trials), 2))
    cut = f[rows]
    for stage, count in enumerate((6, 12), start=1):
        new = np.full_like(trials, np.nan)
        for k in range(count):
            q = cut % count == k
            t = (cut % 3 == k % 3) & ~q
            level = (cut[t] % 6 == k % 6).astype(int)
            offset = logits[level, t]
            X = trials[:, t]
            beta = np.zeros(len(trials))
            for _ in range(10):
                p = expit(offset + X * beta[:, None])
                grad = (X * (p - y[rows[t]])).sum(1) + sc.PENALTY * beta
                info = (X**2 * p * (1 - p)).sum(1) + sc.PENALTY
                beta -= grad / info
            assert abs(grad).max() < 1e-8
            new[:, q] = expit(logits[stage, q] + trials[:, q] * beta[:, None])
        np.testing.assert_allclose(new[0], pairs[stage - 1][1][0, rows], atol=1e-6, rtol=0)
        cv.equal(new[0] >= 0.5, pairs[stage - 1][1][0, rows] >= 0.5)
        old = base[stage, rows]
        stats[:, 0] += ((new >= 0.5) == y[rows]).sum(1) - ((old >= 0.5) == y[rows]).sum()
        stats[:, 1] += np.log(np.where(y[rows], new / old, (1 - new) / (1 - old))).sum(1)
    return dict(
        seed=SEED,
        shuffled=999,
        counts=np.bincount(strata).tolist(),
        observed=(stats[0] / 2).tolist(),
        upper=(stats >= stats[0] - 1e-12).mean(0).tolist(),
    )


def run():
    x, y, g, ids = cv.b.load_manifest()
    n = len(y)
    designs, counts, idx, strata = features(x, g, ids, n)
    r = rb.report("route_europa")
    path = rb.ev.ROOT / r["cache"]
    assert cv.b.sha256(path) == r["sha256"]
    _, _, _, names, tags, _ = po.load()
    fold = sc.tw.folds(g, n)
    inv = np.unique(g[:n], return_inverse=True)[1]
    chosen = [names.index(key) for key in ("new", "sixfold", "twelvefold")]
    cv.equal(tags[chosen][:, inv], np.stack([fold % a for a in (3, 6, 12)]))
    with np.load(path) as z:
        cv.equal(z["ids"], ids)
        cv.equal(z["panels"], names)
        base = z["dev"][chosen]
    pairs, details = zip(*(sc.predict(y, g, fold, base, designs, k) for k in (6, 12)), strict=True)
    for old, new in pairs:
        for table, p in zip(designs, new, strict=True):
            outside = table[0, :, 0] == 0
            np.testing.assert_allclose(old[outside], p[outside], rtol=0, atol=1e-14)
            cv.equal(old[outside] >= 0.5, p[outside] >= 0.5)
            p[outside] = old[outside]
    order, ok = cv.up.sleep_propensity.assess(y, g, pairs, NAMES)
    block, good = cv.up.sleep_propensity.assess(y, (g[:n] - 1) // 128, pairs, NAMES)
    check = permutation(y, fold, base, idx, strata, designs[0][0, idx, 0], pairs)
    primary = [po.paired(y, idx, old, out[0]) for old, out in pairs]
    top = all(order[NAMES[0]][k][0] > max(order[v][k][0] for v in NAMES[1:]) for k in ("net", "log_gain"))
    passed = ok and good and top and all(p["net"] > 0 and p["log_gain"] > 0 for p in primary)
    print(primary, check, flush=True)
    result = dict(
        protocol=PROTOCOL,
        source=r["sha256"],
        counts=counts,
        panels=[6, 12],
        penalty=sc.PENALTY,
        order=order,
        block=block,
        permutation=check,
        primary=primary,
        advance=bool(passed),
        weights=[[a["weights"][0] for a in d] for d in details],
        limits="The two splits share outcomes. Companion posterior comes from visible manifest fields only.",
    )
    (cv.REPORT / "companion_age.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
