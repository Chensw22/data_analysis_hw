"""Learn an age-gap effect conditional on the largest observed expense in a booking."""

from collections import Counter
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from experiments.local_d14 import mars_destination
from experiments.local_d14.child_gap import PANELS, save
from experiments.local_d14.roster_contrasts import (
    CACHE,
    FEES,
    ROOT,
    align,
    compare,
    evaluate,
    odds,
    paired,
    sha256,
)
from experiments.fmixed_d14.run import inner_teacher
from experiments.solo_zones_d14.affinity import inputs
from full_roster_booking_validation_n23 import predictor

SOURCE = CACHE / "mars_destination.npz"
SEED = 20270117
THRESHOLDS = np.arange(6, 25)


def load():
    x, y, g, ids, refs, hard, blocks = mars_destination.load()
    with np.load(SOURCE) as z:
        for k, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[k], v)
        for k in PANELS:
            refs[k] = z["chosen" if k == "mixed" else k]
            hard &= (refs[k][: len(y)] >= 0.5) != y
    assert hard.sum() == 658
    return x, y, g, ids, refs, hard, blocks


def features(x, g):
    fees = x[FEES].fillna(0).to_numpy(float)
    largest = fees == fees.max(axis=1)[:, None]
    weight = largest / largest.sum(axis=1, keepdims=True)
    age = x.Age.to_numpy(float)
    paid = np.flatnonzero(fees.sum(axis=1) > 0)
    idx = pd.DataFrame(dict(booking=g[paid], row=paid))
    pairs = idx.merge(idx, on="booking")
    i, j = pairs[["row_x", "row_y"]].to_numpy().T
    i, j = i[i != j], j[i != j]
    np.testing.assert_array_equal(g[i], g[j])
    counts = np.bincount(i, minlength=len(g))
    gap = abs(age[i] - age[j])
    fields = []
    for t in THRESHOLDS:
        contrast = np.nan_to_num(np.tanh((t - gap) / 5))
        z = np.bincount(i, weights=contrast, minlength=len(g)) / np.maximum(1, counts)
        fields.extend(weight.T * z)
    return np.asarray(fields), counts > 0


def name(idx):
    t, col = divmod(int(idx), len(FEES))
    return f"{FEES[col]}_{THRESHOLDS[t]}"


def select(grad, info):
    slope = grad / (16 + info)
    evidence = 0.5 * (grad * slope - np.log1p(info / 16))
    idx = evidence.argmax(axis=0)
    return idx, np.take_along_axis(slope, idx[None], axis=0)[0]


def estimate(z, t, q, d, w):
    a = z[:, t]
    idx, b = select(a @ d, a**2 @ w)
    return z[idx, q] * b, dict(winner=name(idx), slope=round(float(b), 6))


def resample(z, g, block, shift, bases):
    # Resample whole orders, holding the inner teacher predictions fixed.
    _, t, q, d, w = block
    _, code = np.unique(g[t], return_inverse=True)
    size = code.max() + 1
    rng = np.random.default_rng(SEED)
    a = z[:, t]
    terms = np.array([np.bincount(code, weights=v) for v in np.vstack((a * d, a**2 * w))])
    votes = {k: np.zeros(len(q), int) for k in bases}
    selections = Counter()
    for _ in range(16):
        weights = rng.multinomial(size, np.ones(size) / size, size=64)
        idx, b = select(*np.split(terms @ weights.T, 2))
        selections.update(name(v) for v in idx)
        proposed = z[idx[:, None], q] * b[:, None]
        for k, base in bases.items():
            votes[k] += np.sum((odds(base) + proposed >= 0) != (base >= 0.5), axis=0)
    details = {}
    for k, base in bases.items():
        flipped = (odds(base) + shift >= 0) != (base >= 0.5)
        details[k] = dict(
            changes=int(flipped.sum()),
            up=int((flipped & (base < 0.5)).sum()),
            sorted_support=np.sort(votes[k][flipped] / 1024).round(4).tolist(),
        )
    return dict(winners=dict(selections.most_common()), predictions=details)


def additional(x, y, g, ids, z, *, seed=SEED, estimator=estimate):
    n = len(y)
    df = pd.read_csv(ROOT / "data/official/train.csv").drop(columns=["Transported", "Name"])
    np.testing.assert_array_equal(df.PassengerId, ids[:n])
    models = {k: predictor(k, df, y.astype(bool)) for k in ("cat", "budget")}
    design = np.c_[inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)]
    pred = {k: np.full(n, np.nan) for k in models}
    delta = np.full(n, np.nan)
    selected = []
    folds = []
    for i, (t, q) in enumerate(GroupKFold(6, shuffle=True, random_state=seed).split(y, groups=g[:n])):
        assert not np.intersect1d(g[t], g[q]).size and np.isnan(delta[q]).all()
        p = inner_teacher(design, g, y, t)[t]
        delta[q], rule = estimator(z, t, q, y[t] - p, p * (1 - p))
        selected.append(rule)
        for k, model in models.items():
            pred[k][q] = model(t, q, i)
        folds.append(q)
    assert np.isfinite(delta).all() and all(np.isfinite(p).all() for p in pred.values())
    out = dict(seed=seed, selection=selected)
    for k, base in pred.items():
        row = compare(y, base, delta, np.arange(n))
        row["by_fold"] = [compare(y, base, delta, q)["net"] for q in folds]
        assert sum(row["by_fold"]) == row["net"]
        row["orders"] = paired(g, y, base, delta)
        out[k] = row
        print(k, row)
    return out


def run():
    x, y, g, ids, refs, hard, blocks = load()
    n = len(y)
    z, target = features(x, g)
    panels = {}
    selected = []
    for key, t, q, d, w in blocks:
        assert not np.intersect1d(g[t], g[q]).size
        panel = panels.setdefault(key, np.full(len(g), np.nan))
        assert np.isnan(panel[q]).all()
        panel[q], rule = estimate(z, t, q, d, w)
        selected.append(dict(panel=key, **rule))
    main = align(panels, n), panels["full"][n:]
    stats = evaluate(y, g, refs, hard, main)
    before, after = np.ones((2, n), bool)
    for k in PANELS:
        before &= (refs[k][:n] >= 0.5) != y
        after &= (odds(refs[k][:n]) + main[0][k] >= 0) != y
        if k != "mixed":
            tag = "fresh" if k == "aligned" else k
            folds = [compare(y, refs[k], main[0][k], q)["net"] for name, _, q, _, _ in blocks if name == tag]
            assert sum(folds) == stats[k]["net"]
            stats[k]["by_fold"] = folds
        print(k, stats[k]["correct"], stats[k]["accuracy"], stats[k]["orders"]["interval"], flush=True)
    block = next(b for b in blocks if b[0] == "full")
    np.testing.assert_array_equal(block[2], np.arange(n, len(g)))
    stability = resample(z, g, block, main[1], {k: refs[k][n:] for k in ("mixed", "legacy")})
    print(stability["predictions"], flush=True)
    result = dict(
        method="Among passengers with a positive recorded expense, take mean tanh((threshold - absolute age difference)/5) to all other payers on their order. Missing ages contribute zero. Weight by maximum expense category, splitting ties equally. Fit one of 5 categories x 19 age thresholds on training-fold inner residuals only, using marginal log evidence with penalty 16.",
        limits="Roughly 600 related party features and over 100 further combinations explored. Outer labels used in earlier screening. The extra tree models use a fresh partition under 3538de4, still on the same labels. The 1024 order bootstrap refits the selection and slope with fixed inner predictions.",
        source=sha256(SOURCE),
        selection=selected,
        stability=stability,
        before=int(before.sum()),
        after=int(after.sum()),
        recovered=int((before & ~after).sum()),
        introduced=int((after & ~before).sum()),
        persistent_before=int(hard.sum()),
        persistent_after=int((hard & after).sum()),
        eligible_train=int(target[:n].sum()),
        eligible_test=int(target[n:].sum()),
        validation=stats,
        trees=additional(x, y, g, ids, z),
    )
    save("payer_gap", ids, y, g, refs, target, main, result, keys=PANELS)
    print(result["test"], result["after"], result["persistent_after"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
