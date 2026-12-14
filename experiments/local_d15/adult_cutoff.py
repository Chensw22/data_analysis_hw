"""Average possible age discontinuities using residuals within training bookings."""

import json
import numpy as np
from scipy.special import expit, logit, softmax
from threadpoolctl import threadpool_limits
from experiments.local_d14 import signed_tariff
from experiments.local_d15.linear_location import cv, panels

CUTS = np.arange(30, 61)
NAMES = ("average", "best", "centered_45", "older_45", "linear")


def design(x, g, n):
    assert "Transported" not in x
    age = x.Age.to_numpy(float)
    eligible = (cv.at.profiles(x, g)[0] == 4) & (age >= 25)
    i = np.flatnonzero(eligible[:n])
    side = x.Side.fillna("?").to_numpy()[i]
    peak = (side == "S") & x.CabinNumber.between(750, 1150).fillna(False).to_numpy(bool)[i]
    solo = x.BookingSize.to_numpy()[i] == 1
    strata = np.unique(side, return_inverse=True)[1] * 4 + 2 * solo + peak
    rng = np.random.default_rng(20270212)
    values = np.tile(age[i], (1000, 1))
    for key in np.unique(strata):
        use = np.flatnonzero(strata == key)
        values[1:, use] = age[i[use]][rng.random((999, len(use))).argsort(axis=1)]
        assert (np.sort(values[:, use], axis=1) == np.sort(age[i[use]])).all()
    return i, values, int(eligible[n:].sum())


def fit(a, b, labels, teacher, prior):
    # Each row is either the observed ages or one shared permutation.
    w = teacher * (1 - teacher)
    residual = labels - teacher
    z = (a[:, None, :] >= CUTS[:, None]).astype(float)
    fraction = (z @ w) / w.sum()
    gradient = (z @ residual) - fraction * residual.sum()
    info = w.sum() * fraction * (1 - fraction)
    beta = gradient / (16 + info)
    weights = softmax(0.5 * (beta * gradient - np.log1p(info / 16)), axis=1)
    eta = logit(prior)
    delta = beta[:, :, None] * ((b[:, None, :] >= CUTS[:, None]) - fraction[:, :, None])
    predicted = expit(eta + delta)
    mean = np.einsum("ij,ijk->ik", weights, predicted)
    return mean, predicted[0], weights[0]


def controls(a, b, labels, teacher, prior):
    w = teacher * (1 - teacher)
    center = (a @ w) / w.sum()
    u = np.array([a >= 45, (a - center) / 20])
    z = np.array([b >= 45, (b - center) / 20])
    beta = u @ (labels - teacher) / (16 + u**2 @ w)
    return expit(logit(prior) + beta[:, None] * z)


def run():
    x, y, g, ids, base = cv.at.inputs()
    i, ages, test = design(x, g, len(y))
    assert len(i) == 559 and test == 291
    loc = np.full(len(y), -1)
    loc[i] = np.arange(len(i))
    parts = []
    totals = np.zeros((len(ages), 2))
    post = []
    for name, f, p in panels(y, g, ids, base):
        reps = 1 if name == "sixfold" else len(ages)
        out = np.full((reps, len(i)), np.nan)
        alt = np.full((4, len(i)), np.nan)
        key = name if reps > 1 else "new"
        for k, (t, q, ref) in enumerate(signed_tariff.teachers(key, x, y, g, ids, f)):
            cv.equal(t, np.flatnonzero(f != k))
            cv.equal(q, np.flatnonzero(f == k))
            assert not np.intersect1d(g[t], g[q]).size
            mask = loc[t] >= 0
            a, b = loc[t[mask]], loc[q[loc[q] >= 0]]
            params = y[i[a]], ref[mask], p[i[b]]
            for start in range(0, reps, 48):
                sl = slice(start, min(start + 48, reps))
                v, pred, weight = fit(ages[sl][:, a], ages[sl][:, b], *params)
                out[sl, b] = v
                if start == 0:
                    alt[:2, b] = pred[[weight.argmax(), 15]]
                    alt[2:, b] = controls(ages[0, a], ages[0, b], *params)
                    post.append(weight)
        assert np.isfinite(out).all() and np.isfinite(alt).all()
        before = p[i]
        parts.append((before, np.vstack([out[0], alt])))
        if reps > 1:
            totals[:, 0] += ((out >= 0.5) == y[i]).sum(1) - ((before >= 0.5) == y[i]).sum()
            totals[:, 1] += np.log(np.where(y[i], out / before, (1 - out) / (1 - before))).sum(1)
        print(name, int(((before >= 0.5) == y[i]).sum()), (((out[0] >= 0.5) == y[i]).sum()), flush=True)
    tail = (totals >= totals[0] - 1e-8).mean(0)
    earlier, ok = cv.up.sleep_propensity.assess(y[i], g[i], parts[:-1], NAMES)
    last, _ = cv.up.sleep_propensity.assess(y[i], g[i], parts[-1:], NAMES)
    good = (
        ok and (tail <= 0.05).all() and all(last["average"][metric][0] > 0 for metric in ("net", "log_gain"))
    )
    p0 = np.stack([p for p, _ in parts])
    p1 = np.stack([z[0] for _, z in parts])
    older = ages[0] >= 45
    report = dict(
        protocol="ece02fea",
        train=len(i),
        test=test,
        older_45=dict(
            count=int(older.sum()),
            observed=int(y[i][older].sum()),
            expected=float(p0[:, older].sum(1).mean()),
        ),
        order=["mean", "lower", "upper"],
        previous=earlier,
        sixfold=last,
        common_errors=[int(((v >= 0.5) != y[i]).all(0).sum()) for v in (p0, p1)],
        cutoffs=CUTS.tolist(),
        mean_weight=np.mean(post, axis=0).round(6).tolist(),
        modes=CUTS[np.argmax(post, axis=1)].tolist(),
        permutation=dict(count=999, net=float(tail[0]), log_gain=float(tail[1])),
        advance=bool(good),
        limits="Age patterns were inspected previously. Permutations condition on the base predictions and the existing trees. Splits reuse development data.",
    )
    print(report["permutation"], report["common_errors"], report["advance"])
    (cv.REPORT / "adult_cutoff.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
