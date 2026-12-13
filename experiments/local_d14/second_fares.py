"""Evaluate a pooled Earth/Mars adjustment using only historical second-class fare levels."""

import hashlib
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from sklearn.model_selection import GroupKFold
from experiments.fmixed_d14.run import inner_teacher
from experiments.local_d14.evaluate import compare
from experiments.solo_zones_d14.affinity import inputs
from full_roster_booking_validation_n23 import predictor

from experiments.bills_d14.fare_source import source, URL, DIGEST
from experiments.local_d14.roster_contrasts import (
    profiles,
    budgets,
    receipt_features,
    signals,
    score,
    combine,
    single,
    load,
    evaluate,
    CACHE,
    ART,
    ROOT,
    SCORES,
    sha256,
    odds,
    archive,
)
from experiments.local_d14.payer_pair import (
    parent,
    pairs,
    direction,
    draw_counts,
    save,
    KEYS,
    PENALTY as PAIR_PENALTY,
)
from online_iteration_d11 import freeze

PARENT = CACHE / "payer_pair.npz"
LEVELS = CACHE / "second_fares.npy"
PRICE_DIGEST = "de33ecb1cbed55f1cef5f47fc3709de7880f5713e8ef3ecca50afd35354ad62c"
PENALTY = 8


def levels():
    if not LEVELS.exists():
        tab = source()
        fares = np.unique(tab.loc[tab.pclass == 2, "fare"].to_numpy() * 100)
        assert hashlib.sha256(fares.astype("<f8").tobytes()).hexdigest() == PRICE_DIGEST
        np.save(LEVELS, fares)
    fares = np.load(LEVELS)
    assert hashlib.sha256(fares.astype("<f8").tobytes()).hexdigest() == PRICE_DIGEST
    return fares


def distance(bill, fares):
    prices = np.r_[-np.inf, np.sort(fares), np.inf]
    i = np.searchsorted(prices, bill).clip(1, len(prices) - 1)
    return np.minimum(bill - prices[i - 1], prices[i] - bill)


def perturb(bill, earth, mars, prices, y, g, refs, blocks, expected):
    ix = np.flatnonzero((earth | mars)[: len(y)])
    rng = np.random.default_rng(20261224)
    shifts = rng.integers(2, 33, (1000, len(prices))) * rng.choice([-1, 1], (1000, len(prices)))
    shifts[0] = 0
    z = np.empty((len(shifts), len(ix)), bool)
    for i, shift in enumerate(shifts):
        d = distance(bill[ix], prices + shift)
        z[i] = np.where(earth[ix], d <= 1, d > 30)
    return draw_counts(z, ix, y, g, refs, blocks, expected, PENALTY)


def backup(ids, y, g, refs, common, delta):
    n = len(y)
    base = refs["legacy"][n:]
    label = odds(base) + delta[1] >= 0
    flips = label != (base >= 0.5)
    prior = archive(ids[n:])
    files = [
        *sorted((ART / "local_d14/shortlist").glob("*.csv")),
        *(
            ART / f"proposal_d14_{k}/submission.csv"
            for k in ("age_band", "itinerary_paid_up", "itinerary_joint", "roster_rare", "roster_joint")
        ),
    ]
    seen = np.zeros(len(base), bool)
    assert len(files) == 25
    for path in files:
        f = pd.read_csv(path)
        np.testing.assert_array_equal(f.PassengerId, ids[n:])
        assert np.any(label != f.Transported)
        seen |= f.Transported.to_numpy() != (base >= 0.5)
    closest = min(int(np.sum(label != v)) for v in prior.values())
    assert closest > 0
    validation = evaluate(y, g, refs, common, delta)
    assert all(v["net"] > 0 and v["log_gain"] > 0 for v in validation.values())
    packet = dict(
        parent=base,
        ids=ids[n:],
        old=np.full(len(base), 0.5),
        new=expit(delta[1]),
        weight=1.0,
        recipe="increment",
    )
    evidence = dict(
        reference="59789584",
        exploratory=True,
        method="Combine rare receipts, complete Earth payer pairs and second-class fare distance on the original public-best probabilities. No surname adjustment.",
        sources={
            str(p.relative_to(ROOT)): sha256(p) for p in (SCORES, LEVELS, ART / "local_d14/reference.npz")
        },
        validation={
            k: {f: r[f] for f in ("rows", "fixed", "harmed", "net", "log_gain")}
            for k, r in validation.items()
        },
        details="reports/local_d14/second_fares.json",
    )
    proposal = freeze("receipt_mix", packet, evidence, batch="d14")
    np.testing.assert_array_equal(pd.read_csv(ART / proposal / "submission.csv").Transported, label)
    return dict(
        proposal=proposal,
        validation=validation,
        changed=int(flips.sum()),
        nearest_submitted=closest,
        outside_25=int((flips & ~seen).sum()),
    )


def transfer_check(x, y, g, ids, high, solo, signed, tariff):
    # Refit both comparison models and all corrections on a new partition of the same labels.
    seed = 20261225
    n = len(y)
    raw = pd.read_csv(ROOT / "data/official/train.csv").drop(columns=["Transported", "Name"])
    np.testing.assert_array_equal(ids[:n], raw.PassengerId)
    fits = {k: predictor(k, raw, y.astype(bool)) for k in ("cat", "budget")}
    pred = {k: np.full(n, np.nan) for k in fits}
    design = np.array([high, solo, signed, tariff], float)
    penalty = np.array([8, 8, PAIR_PENALTY, PENALTY])
    features = np.c_[inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)]
    adjust = np.full((4, n), np.nan)
    folds = []
    for i, (t, q) in enumerate(GroupKFold(6, shuffle=True, random_state=seed).split(y, groups=g[:n])):
        assert not np.intersect1d(g[t], g[q]).size and np.isnan(adjust[:, q]).all()
        p = inner_teacher(features, g, y, t)[t]
        a = design[:, t]
        beta = (a @ (y[t] - p)) / (penalty + (a * a) @ (p * (1 - p)))
        adjust[:, q] = beta[:, None] * design[:, q]
        for k, fit in fits.items():
            pred[k][q] = fit(t, q, i)
        folds.append(q)
    assert np.isfinite(adjust).all() and all(np.isfinite(v).all() for v in pred.values())
    rare = np.maximum(adjust[0], adjust[1])
    changes = dict(rare=rare, pair=adjust[2], fare=adjust[3], all_three=rare + adjust[2] + adjust[3])
    results = {}
    for k, p in pred.items():
        results[k] = {name: compare(y, p, v, np.arange(n)) for name, v in changes.items()}
        results[k]["folds"] = [compare(y, p, changes["all_three"], q)["net"] for q in folds]
    return dict(seed=seed, outer="six folds by booking", results=results)


def run():
    x, y, g, ids, refs, common, blocks = parent(PARENT)
    n = len(y)
    cell = profiles(x, g)[0]
    total, count, home, positive = budgets(x, g, cell)
    bill = total + 0.5 * count
    prices = levels()
    d = distance(bill, prices)
    high, solo = receipt_features(x, g, cell)
    earth = positive & (home == 0)
    mars = positive & (home == 1) & ~high
    e = earth & (d <= 1)
    m = mars & (d > 30)
    z = e | m
    shift = signals(z, blocks, n, PENALTY)
    check = score(y, refs, shift)
    report = dict(
        method="Approximate complete positive bills by the sum plus half the count of positive charges. Take the distance to the closest of 47 second-class prices scaled by 100. Pool Earth distance <=1 and Mars distance >30 excluding the prior isolated high Mars bills. Fit one coefficient on inner training residuals, penalty 8.",
        limits="Exploratory after screening classes, price gaps, exclusions, and penalties. Comparisons reuse labels. Null counts do not adjust for this search. Amounts alone cannot establish data provenance. Isolated high bills use the full unlabeled roster. Historical replay excludes 161 passengers and is affected by indirect calibration overlap.",
        source=dict(url=URL, sha256=DIGEST, fields=["pclass", "fare"], price_sha256=PRICE_DIGEST),
        parent_sha256=sha256(PARENT),
        coefficient=float(shift[1].min()),
        groups={
            k: dict(
                train=int(v[:n].sum()),
                test=int(v[n:].sum()),
                positive=int(y[v[:n]].sum()),
                expected_fourfold=round(float(refs["aligned"][:n][v[:n]].sum()), 3),
            )
            for k, v in dict(earth=e, mars=m).items()
        },
        validation=evaluate(y, g, refs, common, shift),
        score_fields=["net", "log_gain"],
        ablation={
            k: score(y, refs, signals(v, blocks, n, PENALTY))
            for k, v in dict(earth=e, mars=m, without_rarity=e | (positive & (home == 1) & (d > 30))).items()
        },
        penalties={str(p): score(y, refs, signals(z, blocks, n, p)) for p in (4, 8, 16, 24, 32)},
        thresholds={
            f"{a}_{b}": score(y, refs, signals((earth & (d <= a)) | (mars & (d > b)), blocks, n, PENALTY))
            for a in (0.5, 1, 1.5)
            for b in (16, 24, 30, 36, 48)
        },
        displacements={},
        placebo=dict(
            method="Independently shift each level by a random sign times a uniform integer from 2 to 32. Refit for each draw. Count matching or exceeding the unshifted gain.",
            seed=20261224,
            repeats=999,
            counts=perturb(bill, earth, mars, prices, y, g, refs, blocks, check),
        ),
    )
    for offset in (-64, -32, -16, -8, -4, -2, 2, 4, 8, 16, 32, 64):
        gap = distance(bill, prices + offset)
        report["displacements"][str(offset)] = score(
            y, refs, signals((earth & (gap <= 1)) | (mars & (gap > 30)), blocks, n, PENALTY)
        )
    parts = signals([high, solo], blocks, n, 8)
    rare = combine(single(parts, 0), single(parts, 1), np.maximum)
    signed = direction(total, *pairs(g, cell < 2, total))
    report["tree_check"] = transfer_check(x, y, g, ids, high, solo, signed, z)
    print(report["tree_check"], flush=True)
    pair = signals(signed, blocks, n, PAIR_PENALTY)
    bundle = combine(shift, combine(rare, pair, np.add), np.add)
    # Replay the three adjustments on the same older parent to compare their contribution.
    old = load()[4]
    report["transfer_ablation"] = {
        k: score(y, old, v) for k, v in dict(rare=rare, pairs=pair, fares=shift, all_three=bundle).items()
    }
    report["backup"] = backup(ids, y, g, old, common, bundle)
    save("second_fares", ids, y, g, refs, z, shift, report)
    print(check, report["groups"], report["placebo"]["counts"], report["test"])
    print({k: report["validation"][k]["accuracy"] for k in KEYS})


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
