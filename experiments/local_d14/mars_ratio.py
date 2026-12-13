"""A split log-density correction on service-majority Mars bills, for public-best transfer."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from experiments.local_d14 import bill_ratios as parent
from experiments.local_d14.roster_contrasts import (
    ART,
    ROOT,
    REPORT,
    align,
    archive,
    compare,
    evaluate,
    odds,
    score,
    sha256,
    signals,
)
from experiments.fmixed_d14.run import inner_teacher
from experiments.solo_zones_d14.affinity import inputs
from full_roster_booking_validation_n23 import predictor
from online_iteration_d11 import freeze

METHOD = (
    "Starting at 59789584, adjust only Mars service-majority complete bills. Compare cross-booking "
    "counts within one unit of exp(-0.0939) times the adjusted bill vs the original bill. "
    "Use log1p count difference, with separate coefficients for its positive and negative parts "
    "on inner CatBoost residuals with penalty 8."
)
SEED = 20270114
PENALTY = 8


def fields(data, ref=None, peak=parent.MARS):
    g, value, service, mars, _ = data
    d, z = parent.counts(g, value, mars, [-peak, 0.0], ref=ref)
    diff = (np.log1p(d) - np.log1p(z)) * service
    return np.array([np.maximum(diff, 0.0), np.minimum(diff, 0.0)])


def estimate(z, t, d, w):
    a = z[:, t]
    return (a @ d) / (PENALTY + a**2 @ w)


def restricted(data, blocks, n):
    res = {}
    for tag, t, q, d, w in blocks:
        train = np.zeros(len(data[0]), bool)
        train[t] = True
        z = fields(data, train)
        res.setdefault(tag, np.full(len(train), np.nan))[q] = estimate(z, t, d, w) @ z[:, q]
    return align(res, n), res["full"][n:]


def trees(x, y, g, ids, z):
    # Separate training of two base models and a three-fold inner residual estimator.
    n = len(y)
    raw = pd.read_csv(ROOT / "data/official/train.csv").drop(columns=["Transported", "Name"])
    np.testing.assert_array_equal(raw.PassengerId, ids[:n])
    fits = {k: predictor(k, raw, y.astype(bool)) for k in ("cat", "budget")}
    pred = {k: np.full(n, np.nan) for k in fits}
    delta = np.full(n, np.nan)
    features = np.c_[inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)]
    folds = []
    for i, (t, q) in enumerate(GroupKFold(6, shuffle=True, random_state=SEED).split(y, groups=g[:n])):
        assert not np.intersect1d(g[t], g[q]).size and np.isnan(delta[q]).all()
        p = inner_teacher(features, g, y, t)[t]
        delta[q] = estimate(z, t, y[t] - p, p * (1 - p)) @ z[:, q]
        for k, f in fits.items():
            pred[k][q] = f(t, q, i)
        folds.append(q)
    assert np.isfinite(delta).all() and all(np.isfinite(p).all() for p in pred.values())
    out = {}
    for k, p in pred.items():
        out[k] = compare(y, p, delta, np.arange(n))
        out[k]["by_fold"] = [compare(y, p, delta, q)["net"] for q in folds]
    return out


def run():
    x, y, g, ids, refs, hard, blocks = parent.load()
    n = len(y)
    data = parent.inputs(x, g)
    z = fields(data)
    np.testing.assert_allclose(z.sum(0), parent.design(data)[0], atol=1.0e-12, rtol=0)
    main = parent.fit(z, blocks, n, PENALTY)
    base = refs["legacy"][n:]
    final = expit(odds(base) + main[1])
    label = final >= 0.5
    flip = (base >= 0.5) != label
    assert np.all(label[flip]) and np.all(z[0, n:][flip] > 0)
    stats = evaluate(y, g, refs, hard, main)
    for key, row in stats.items():
        if key == "mixed":
            continue
        tag = {"legacy": "fold", "alternate": "alt", "aligned": "fresh"}.get(key, key)
        row["by_fold"] = [
            compare(y, refs[key], main[0][key], q)["net"] for k, _, q, _, _ in blocks if k == tag
        ]
        assert sum(row["by_fold"]) == row["net"]
    print(score(y, refs, main), flush=True)

    def check(part):
        pred = odds(base) + part[1] >= 0
        return dict(
            validation=score(y, refs, part),
            changes=int((pred != (base >= 0.5)).sum()),
            disagreements=int((pred != label).sum()),
        )

    controls = {
        "training_neighbors": check(restricted(data, blocks, n)),
        "single_coefficient": check(signals(z.sum(0), blocks, n, 16)),
    }
    for peak in (0.0936, 0.0942, 0.0929, 0.0949):
        controls[str(peak)] = check(parent.fit(fields(data, peak=peak), blocks, n, PENALTY))
    for pen in (4, 16):
        controls["penalty_" + str(pen)] = check(parent.fit(z, blocks, n, pen))
    print(controls["training_neighbors"], flush=True)
    extra = trees(x, y, g, ids, z)
    print(extra, flush=True)
    history = archive(ids[n:])
    nearest = min(int(np.sum(v != label)) for v in history.values())
    assert nearest > 0
    details = REPORT / "mars_ratio.json"
    summary = dict(
        method=METHOD,
        source=sha256(parent.SOURCE),
        limits="Sign, populations and penalty are exploratory. All validation panels reuse the same labeled people. Legacy has 8532 rows and is a proxy. No outcomes come from test passengers. Only the two new CatBoost checks use the fresh six-fold grouping.",
        terms=["positive", "negative"],
        counts_train=np.count_nonzero(z[:, :n], axis=1).tolist(),
        counts_test=np.count_nonzero(z[:, n:], axis=1).tolist(),
        slopes=[float(np.mean(main[1][a != 0] / a[a != 0])) for a in z[:, n:]],
        validation=stats,
        score_fields=["net", "log_gain"],
        controls=controls,
        extra_seed=SEED,
        extra=extra,
        test=dict(changed=int(flip.sum()), nearest_submitted=nearest),
    )
    details.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    packet = dict(
        ids=ids[n:],
        parent=base,
        old=np.full(len(base), 0.5),
        new=expit(main[1]),
        recipe="increment",
        weight=1.0,
    )
    evidence = dict(
        reference="59789584",
        exploratory=True,
        method=METHOD,
        sources={
            str(p.relative_to(ROOT)): sha256(p)
            for p in (parent.SOURCE, details, ART / "local_d14/reference.npz")
        },
        validation=score(y, refs, main),
        score_fields=["net", "log_gain"],
        extra=extra,
        nearest_submitted=nearest,
    )
    name = freeze("mars_ratio", packet, evidence, batch="d14")
    np.testing.assert_array_equal(pd.read_csv(ART / name / "submission.csv").Transported, label)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
