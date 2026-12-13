"""Infer abrupt shifts in the probability for Earth G passengers with no positive charges.

At a cut, draw a new intercept for the whole stretch. The forward and
backward recursions integrate both endpoints and heights of the steps over
training bookings, with a separate unknown length scale on each side.
"""

from itertools import product
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from threadpoolctl import threadpool_limits

from experiments.cabin_party_d14.worker import ART, TAGS, eligible, load_manifest, split
from experiments.local_d14.evaluate import odds, compare
from experiments.fmixed_d14.run import setup

OUT = ART / "solo_zones_d14"
# A concentrated ordinary regime and rare stretches of near certainty.
LEVELS = np.r_[-5.0, -3.0, np.arange(-1.8, 1.81, 0.2), 3.0, 5.0]
MASS = np.exp(-0.5 * (LEVELS / 0.55) ** 2)
MASS[[0, 1, -2, -1]] = [0.08, 0.15, 0.15, 0.08]
MASS /= MASS.sum()
LENGTHS = np.array([45.0, 180.0, 720.0, np.inf])


def posterior(emissions, keep, prior=MASS):
    # keep[i] gives the probability of no reset between sites i and i+1,
    # for each possible spatial range. The first site is stationary.
    n, d = emissions.shape
    k = keep.shape[1]
    alpha = np.empty((n, k, d))
    normalizer = np.empty((n, k, 1))
    a = prior
    for j in range(n):
        if j:
            a = prior + keep[j - 1] * (alpha[j - 1] - prior)
        b = emissions[j] * a
        normalizer[j] = b.sum(-1, keepdims=True)
        alpha[j] = b / normalizer[j]
    ll = np.log(normalizer[:, :, 0]).sum(0)
    weights = softmax(ll)
    smoothed = np.empty_like(emissions)
    right = 1.0
    for j in reversed(range(n)):
        smoothed[j] = weights @ (alpha[j] * right)
        if j:
            message = right * emissions[j] / normalizer[j]
            pooled = (message @ prior)[:, None]
            right = pooled + keep[j - 1] * (message - pooled)
    return logsumexp(ll) - np.log(k), smoothed, weights


def design(x, g):
    years = x.Age.fillna(25.0).to_numpy()
    solo = np.bincount(g)[g] == 1
    sleep = pd.get_dummies(x.CryoSleep, dummy_na=True, dtype=float).to_numpy()
    route = pd.get_dummies(x.Destination, dummy_na=True, dtype=float).to_numpy()
    ages = np.exp(
        -0.5 * ((years[:, None] - [4, 12, 16, 21, 28, 36, 48, 62]) / [4, 3, 2.5, 3, 5, 6, 8, 10]) ** 2
    )
    status = np.c_[
        0.45 * sleep, 0.35 * route, 0.28 * ages, 0.25 * (years <= 12), 0.24 * solo, 0.24 * x.Age.isna()
    ]
    # Spending is always that of a companion on the selected rows.
    others = x.TotalPaid.fillna(0).gt(0).groupby(g).transform("sum").to_numpy()
    cov = np.c_[np.ones(len(g)), status, 0.15 * others, 0.45 * status * solo[:, None]]
    star = x.Side.eq("S").fillna(False).to_numpy(bool)
    pos = x.CabinNumber.to_numpy()
    return cov, star, pos, solo


def sequence(pos, star, t, q):
    # Same observed cabin has one state. All training and query rows sharing
    # a booking are on the same side of the split.
    r = np.r_[t, q]
    chunks = []
    for side in (False, True):
        idx = np.flatnonzero(star[r] == side)
        location, code = np.unique(pos[r[idx]], return_inverse=True)
        limit = np.sum(idx < len(t))
        retain = np.exp(-np.diff(location)[:, None, None] / LENGTHS[None, :, None])
        chunks.append((idx, code, limit, retain))
    return chunks


def inference(x, y, t, q, chunks, beta):
    r = np.r_[t, q]
    logits = (x[r] @ beta)[:, None] + LEVELS
    logp = -np.logaddexp(0, (1 - 2 * y[t].astype(float))[:, None] * logits[: len(t)])
    p = expit(logits)
    mean = np.empty(len(r))
    logmass = 0.0
    posterior_length = []
    for idx, code, limit, keep in chunks:
        emission = np.zeros((len(keep) + 1, len(LEVELS)))
        np.add.at(emission, code[:limit], logp[idx[:limit]])
        ll, smooth, w = posterior(np.exp(emission), keep)
        logmass += ll
        posterior_length.append(w)
        mean[idx] = np.sum(p[idx] * smooth[code], axis=1)
    grad = x[t].T @ (mean[: len(t)] - y[t]) + beta
    return 0.5 * beta @ beta - logmass, grad, mean[len(t) :], np.array(posterior_length)


def fit(x, y, t, q, star, pos):
    chunks = sequence(pos, star, t, q)

    def loss(beta):
        return inference(x, y, t, q, chunks, beta)[:2]

    res = minimize(
        loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options={"ftol": 1e-9, "maxiter": 120}
    )
    assert res.success, res.message
    _, _, p, weights = inference(x, y, t, q, chunks, res.x)
    assert np.all((p > 0) & (p < 1))
    return p, weights


def smooth_control(x, y, t, q, star, pos):
    # Identical individual features, continuous position effect.
    r = np.r_[t, q]
    basis = np.exp(-0.5 * ((pos[r, None] - np.arange(0, 1600, 100)) / 95.0) ** 2)
    z = np.c_[x[r], 0.7 * basis * star[r, None], 0.7 * basis * ~star[r, None]]
    a = z[: len(t)]

    def obj(b):
        h = a @ b
        return np.sum(np.logaddexp(0, h) - y[t] * h) + 0.5 * b @ b, a.T @ (expit(h) - y[t]) + b

    res = minimize(obj, np.zeros(a.shape[1]), jac=True, method="L-BFGS-B", options={"ftol": 1e-10})
    assert res.success
    return expit(z[len(t) :] @ res.x)


def check():
    # Enumerate all paths of a tiny chain to verify the range mixture.
    prior = np.array([0.2, 0.3, 0.5])
    emission = np.array([[0.7, 0.4, 0.5], [0.1, 0.5, 0.3], [1.0, 1.0, 1.0], [0.9, 0.2, 0.8]])
    keep = np.array([[0.1, 0.9], [0.3, 0.7], [0.4, 0.6]])[:, :, None]
    ll, p, w = posterior(emission, keep, prior)
    exact = np.zeros_like(p)
    model = np.zeros(len(w))
    for k in range(len(w)):
        for path in product(range(3), repeat=4):
            mass = prior[path[0]] * emission[0, path[0]]
            for j in range(1, 4):
                prob = keep[j - 1, k, 0]
                mass *= emission[j, path[j]] * ((1 - prob) * prior[path[j]] + prob * (path[j] == path[j - 1]))
            exact[np.arange(4), list(path)] += mass
            model[k] += mass
    np.testing.assert_allclose(np.exp(ll), model.mean(), rtol=1e-11)
    np.testing.assert_allclose(p, exact / model.sum(), rtol=1e-11)
    np.testing.assert_allclose(w, model / model.sum(), rtol=1e-11)


def forecasts():
    x, y, g, ids = load_manifest()
    active = eligible(x)
    cov, star, pos, solo = design(x, g)
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        t, q = split(tag)
        assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
        t, q = t[active[t]], q[active[q]]
        p, w = fit(cov, y, t, q, star, pos)
        baseline = smooth_control(cov, y, t, q, star, pos)
        np.savez_compressed(
            OUT / f"{tag}.npz", t=t, q=q, ids=ids[q], labels=y[t], p=p, smooth=baseline, ranges=w
        )
        print(tag, len(q), w.round(2).tolist(), flush=True)


def read():
    ids, g, y, refs, parts = setup()
    x, truth, orders, roster = load_manifest()
    n = len(y)
    for a, b in [(truth, y), (orders, g), (roster, ids)]:
        np.testing.assert_array_equal(a, b)
    active = eligible(x)
    pred = {k: np.full((2, len(p)), np.nan) for k, p in refs.items() if k != "strong"}
    for tag in TAGS:
        t, q = split(tag)
        assert t.max() < n and not np.intersect1d(g[t], g[q]).size
        t, q = t[active[t]], q[active[q]]
        key = tag[:-1] if tag != "full" else "test"
        idx = q if key != "test" else q - n
        with np.load(OUT / f"{tag}.npz") as z:
            for col, v in dict(labels=y[t], t=t, q=q, ids=ids[q]).items():
                np.testing.assert_array_equal(v, z[col])
            assert np.isnan(pred[key][:, idx]).all()
            pred[key][:, idx] = np.stack([z["p"], z["smooth"]])
    pred["strong"] = pred["fresh"]
    for k, p in refs.items():
        use = active[n:] if k == "test" else active[:n]
        np.testing.assert_array_equal(np.isfinite(pred[k]).all(0), use & np.isfinite(p))
    return x, ids, g, y, refs, parts, pred


def assess(state):
    x, ids, g, y, refs, parts, pred = state
    n = len(y)
    known = np.isfinite(refs["fold"])
    common = known & np.logical_and.reduce([(refs[k] >= 0.5) != y for k in ("fold", "alt", "fresh")])
    solo = np.bincount(g)[g] == 1
    seen = np.zeros(len(ids) - n, bool)
    for csv in (ART / "local_d14/shortlist").glob("*.csv"):
        if int(csv.name[:2]) <= 16:
            f = pd.read_csv(csv)
            np.testing.assert_array_equal(ids[n:], f.PassengerId)
            seen |= f.Transported.to_numpy() != (refs["test"] >= 0.5)
    assert seen.sum() == 122
    out = {}
    for k, p in refs.items():
        is_solo = solo[n:] if k == "test" else solo[:n]
        active = np.isfinite(pred[k][0])
        a, b = odds(pred[k])
        base = odds(p)
        for model, d in dict(
            step=a - base,
            smooth=b - base,
            half=0.5 * (a - base),
            contrast=0.5 * (a - b),
            shared=0.5 * (a + b) - base,
        ).items():
            for cohort, m in [("solo", is_solo), ("party", ~is_solo)]:
                row = out.setdefault(cohort + "_" + model, {})
                use = m & active
                shift = np.where(use, d, 0.0)
                if k == "test":
                    flip = (base + shift >= 0) != (p >= 0.5)
                    row[k] = dict(changed=int(flip.sum()), novel=int((flip & ~seen).sum()))
                else:
                    r = compare(y, p, shift, np.flatnonzero(use))
                    r["by_fold"] = [compare(y, p, shift, q)["net"] for q in parts[k]]
                    assert sum(r["by_fold"]) == r["net"]
                    r["common_repairs"] = compare(y, p, shift, np.flatnonzero(common))["fixed"]
                    for direction, original in [("raise", p < 0.5), ("lower", p >= 0.5)]:
                        r[direction] = compare(y, p, shift, np.flatnonzero(use & original))
                    assert r["net"] == r["raise"]["net"] + r["lower"]["net"]
                    row[k] = r
    (OUT / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for name, row in out.items():
        print(
            name,
            *[(v["net"], v["log_gain"], v["common_repairs"]) for k, v in row.items() if k != "test"],
            row["test"],
        )


if __name__ == "__main__":
    with threadpool_limits(1):
        check()
        forecasts()
        assess(read())
