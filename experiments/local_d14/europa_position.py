"""Compare a smooth starboard position effect and linear fees with the current local predictions."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr
from threadpoolctl import threadpool_limits

from experiments.local_d14 import booking3, mars_tariff, repeat_booking
from experiments.local_d14.payer_pair import save
from experiments.local_d14.roster_contrasts import (
    CACHE,
    FEES,
    align,
    compare,
    evaluate,
    odds,
    profiles,
    score,
    sha256,
)

SOURCE = CACHE / "mars_tariff.npz"
REPEAT = repeat_booking.DIR / "comparison.npz"
PANELS = ("mixed", "aligned", "third", "block", "repeat")


def load():
    x, y, g, ids, refs, hard, blocks = mars_tariff.load()
    n = len(y)
    with np.load(SOURCE) as prior, np.load(REPEAT) as rep:
        for key, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(prior[key], v)
            np.testing.assert_array_equal(rep[key], v[:n])
        for k in PANELS[:-1]:
            refs[k] = prior["chosen" if k == "mixed" else k]
        refs["repeat"] = np.r_[rep["mars_tariff"], refs["aligned"][n:]]
        for i in range(3):
            t, q = booking3.split(g, n, i, repeat=True)
            np.testing.assert_array_equal(q, np.flatnonzero(rep["fold"] == i))
            p = rep[f"inner{i}"]
            assert p.shape == t.shape and np.all((p > 0) & (p < 1))
            blocks.append(("repeat", t, q, y[t] - p, p * (1 - p)))
    for k in PANELS:
        hard &= (refs[k][:n] >= 0.5) != y
        np.testing.assert_allclose(refs[k][n:], refs["mixed"][n:], atol=1e-12, rtol=0)
    assert hard.sum() == 760
    return x, y, g, ids, refs, hard, blocks


def design(x, g):
    fees = x[FEES].to_numpy(float)
    eligible = (profiles(x, g)[0] == 3) & np.isfinite(fees).all(axis=1)
    money = np.nan_to_num(fees)
    retail = money[:, 1:3].sum(1)
    personal = money[:, [0, 3, 4]].sum(1)
    target = eligible & (personal > retail)
    deck = x.Deck.fillna("?").to_numpy()[:, None] == np.array(list("ABCDEFG"))
    star = x.Side.eq("S").fillna(False).to_numpy(float)
    pos = x.CabinNumber
    u = (pos / pos.groupby(x.Deck + x.Side).transform("max")).fillna(0.5).to_numpy()
    a = x.Age.fillna(29).to_numpy()
    route = x.Destination.fillna("?").to_numpy()
    vip = x.VIP.eq("True").fillna(False).to_numpy(float)
    size = np.bincount(g)[g]

    def any_in_order(value, threshold):
        sleep = x.CryoSleep.eq(value).fillna(False).to_numpy(bool)
        return np.bincount(g, weights=sleep)[g] > threshold

    # Scales specify the coefficient priors under a common unit ridge penalty.
    group = np.c_[
        1.5 * np.ones(len(g)),
        0.8 * deck,
        0.65 * star,
        0.60 * star[:, None] * deck,
        0.30 * np.log(size),
        0.30 * (size == 1),
        0.22 * (a - 30) / 15,
        0.40 * (a < 18),
        0.26 * (a <= 24),
        0.40 * (a > 45),
        0.39 * (route == "TRAPPIST-1e"),
        0.36 * (route == "55 Cancri e"),
        0.32 * vip,
        0.28 * any_in_order("True", 0),
        0.26 * any_in_order("False", 1),
    ]
    bumps = np.exp(-0.5 * ((u[:, None] - [0.25, 0.5, 0.75]) / 0.2) ** 2)
    position = (star[:, None, None] * deck[:, :, None] * bumps[:, None, :]).reshape(len(g), -1)
    amounts = np.c_[retail, personal, money]
    return eligible, target, group, position, amounts


def fit(z, labels):
    sign = 2.0 * labels - 1.0

    def loss(b):
        a = (z @ b) * sign
        nll = -log_ndtr(a)
        ratio = np.exp(-0.5 * a**2 + nll - 0.5 * np.log(2 * np.pi))
        return nll.sum() + 0.5 * b @ b, b - z.T @ (sign * ratio)

    result = minimize(
        loss, np.zeros(z.shape[1]), method="L-BFGS-B", jac=True, options=dict(ftol=1.0e-10, maxiter=300)
    )
    if not result.success:
        raise ValueError(result.message)
    return result.x


def estimate(z, eligible, y, g, blocks):
    out = {}
    for k, t, q, _, _ in blocks:
        train, ask = t[eligible[t]], q[eligible[q]]
        assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
        b = fit(z[train], y[train])
        a = out.setdefault(k, np.full(len(g), np.nan))
        assert np.isnan(a[q]).all()
        a[q] = 0.0
        a[ask] = odds(ndtr(z[ask] @ b))
    return align(out, len(y)), out["full"][len(y) :]


def shifts(v, refs, target, n):
    d = {}
    for k, eta in v[0].items():
        assert np.array_equal(np.isfinite(eta), np.isfinite(refs[k][:n]))
        d[k] = np.where(target[:n], eta - odds(refs[k][:n]), eta * 0)
    return d, np.where(target[n:], v[1] - odds(refs["mixed"][n:]), 0.0)


def refits(z, eligible, target, y, g, refs, v, seed=20270106, repeats=128):
    # Only the probit model is refitted. Report overlap with the original
    # three-fold development baseline, which remains fixed in this comparison.
    n = len(y)
    i = np.flatnonzero(eligible[:n])
    _, booking = np.unique(g[i], return_inverse=True)
    test = np.flatnonzero(target[n:]) + n
    active = np.flatnonzero(target[:n])
    rng = np.random.default_rng(seed)
    results = []
    altered = (v[1][test - n] >= 0) != (refs["legacy"][test] >= 0.5)
    support = np.zeros(len(test), int)
    for _ in range(repeats):
        fold = (rng.permutation(booking.max() + 1) % 3)[booking]
        d = np.zeros(n)
        for k in range(3):
            t = i[fold != k]
            q = i[(fold == k) & target[i]]
            assert not np.intersect1d(g[t], g[q]).size
            b = fit(z[t], y[t])
            d[q] = odds(ndtr(z[q] @ b)) - odds(refs["third"][q])
            support += (z[test] @ b >= 0) == (v[1][test - n] >= 0)
        row = compare(y, refs["third"], d, active)
        results.append([row["net"], row["log_gain"]])
    a = np.array(results)
    return dict(
        seed=seed,
        repetitions=repeats,
        fixed_reference="third",
        metrics=["net", "log_gain"],
        mean=a.mean(0).round(3).tolist(),
        positive=(a > 0).sum(0).tolist(),
        quantiles_10_50_90=np.quantile(a, [0.1, 0.5, 0.9], axis=0).round(3).tolist(),
        partial_fits=repeats * 3,
        changed_vs_public=int(altered.sum()),
        agreeing_on_changed=support[altered].tolist(),
        always_same=int(np.sum(support == repeats * 3)),
    )


def run():
    x, y, g, ids, refs, hard, blocks = load()
    n = len(y)
    eligible, target, base, pos, bill = design(x, g)
    z = np.c_[base, pos, bill / 5000]
    v = estimate(z, eligible, y, g, blocks)
    main = shifts(v, refs, target, n)
    validation = evaluate(y, g, refs, hard, main)
    for k, tag in (("aligned", "fresh"), ("third", "third"), ("block", "block"), ("repeat", "repeat")):
        row = validation[k]
        row["by_fold"] = [
            compare(y, refs[k], main[0][k], q)["net"] for key, _, q, _, _ in blocks if tag == key
        ]
        assert sum(row["by_fold"]) == row["net"]
    still = hard.copy()
    for k in PANELS:
        still &= (odds(refs[k][:n]) + main[0][k] >= 0) != y
    controls = {}
    for key, h in dict(
        no_position=np.c_[base, bill / 5000],
        individual=np.c_[base, pos, bill[:, 2:] / 5000],
        fraction=np.c_[base, pos, bill / (1 + bill[:, :2].sum(1, keepdims=True))],
        no_demographics=np.c_[base[:, :16], pos, bill / 5000],
    ).items():
        controls[key] = score(y, refs, shifts(estimate(h, eligible, y, g, blocks), refs, target, n))
    controls["other_bills"] = score(y, refs, shifts(v, refs, eligible & ~target, n))
    report = dict(
        method="Ridge probit on complete bills from routing cell 3. Raw fees plus the two family sums in units of 5000. Three smooth position functions on each starboard lane. Fit on all eligible training orders. Replace predictions only if personal charges exceed retail. Mixed averages the two held-out log odds. Test uses a full training refit.",
        limits="Adaptive development. Screened amounts, transformations, planets, link functions, spatial bases, weights and scopes on reused labels. Legacy lacks 161 rows. The additional refits measure partition sensitivity against fixed predictions. No independent test of model selection or online improvement.",
        source_sha256=[sha256(p) for p in (SOURCE, REPEAT)],
        rows=dict(
            fit=int(eligible[:n].sum()),
            train=int(target[:n].sum()),
            test=int(target[n:].sum()),
            prior_common=int(hard.sum()),
            covered=int(hard[target[:n]].sum()),
            still_wrong=int(still.sum()),
        ),
        validation=validation,
        score_fields=["net", "log_gain"],
        controls=controls,
        refits=refits(z, eligible, target, y, g, refs, v),
    )
    save("europa_position", ids, y, g, refs, target, main, report, keys=PANELS)
    for k, h in validation.items():
        print(k, h.get("correct"), h["net"], h["log_gain"], h.get("by_fold"))
    print(report["rows"], report["test"], report["refits"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
