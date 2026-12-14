"""Test correlated price adjustments and heteroscedastic paid-passenger response separately."""

import json
import numpy as np
from scipy.special import expit, logit, ndtr
from threadpoolctl import threadpool_limits
from experiments.local_d14 import latent_price, signed_tariff
from experiments.local_d15 import linear_location as lin
from experiments.local_d15.linear_location import cv

NAMES = ("joint_price", "omit_outer", "item_variance", "bill_variance")


def price_parts(name, f, x, y, g, ids, cell, digest, pooled):
    if name == "sixfold":
        with np.load(cv.OUT / "replay.npz") as z:
            cv.equal(z["fold"], f)
            return z["food_density"], z["ranked"], z["bases"][1], z["price"][1]
    fold, raw, stages, refs = cv.up.extra.source(name, x, y, g, ids)
    cv.equal(f, fold)
    aligned = np.full(len(y), np.nan)
    for k in np.unique(f):
        spec = cv.up.ar.specs(name, int(k), y, g, ids, cell, digest)
        cv.equal(spec["q"], np.flatnonzero((cell[: len(y)] < 4) & (fold == k)))
        cv.equal(spec["t"], np.flatnonzero((cell[: len(y)] < 4) & (fold != k)))
        with np.load(cv.up.ar.OUT / f"{name}{k}.npz") as z:
            for key, val in spec.items():
                cv.equal(z[key], val)
            aligned[spec["q"]] = z["scores"][1]
    return stages[-1], refs["ranked"], raw, cv.price_signal(y, g, f, aligned, pooled)


def coupled(fields, t, labels, teacher, q):
    z = fields[:, t]
    weight = teacher * (1 - teacher)
    gradient = z @ (labels - teacher)
    information = (z * weight) @ z.T + 16 * np.eye(2)
    separate = gradient / np.diag(information)
    joint = np.linalg.solve(information, gradient)
    omit = np.array([separate[0], 0.0])
    return (np.stack([joint, omit]) - separate) @ fields[:, q], np.stack([separate, joint])


def scale_models(arrays, t, labels, q, features):
    blank = np.empty(0, int)
    A, _, R, _, Z, V = arrays
    initial = lin.coefficients(t, blank, arrays, labels, blank, "separate")
    out = []
    tau = []
    for var in (None, *features):
        b, d, e, h = (
            initial
            if var is None
            else lin.coefficients(t, blank, arrays, labels, blank, "separate", initial=initial, variance=var)
        )
        s = A[q] @ b + R[q] @ d
        w = expit(V[q] + Z[q] @ e)
        sd = 1 if var is None else np.sqrt(1 + h[1] * var[q])
        out.append(((1 - w) * ndtr(s / sd) + w * ndtr((s + 3 * h[0]) / sd)).clip(1e-9, 1 - 1e-9))
        if var is not None:
            tau.append(h[1])
    return np.array(out), tau


def run():
    x, y, g, ids, base = cv.at.inputs()
    n = len(y)
    pay, _, arrays = lin.design(x, g, ids)
    i = pay[pay < n]
    cell = cv.at.profiles(x, g)[0]
    digest = cv.up.ar.tables(x, g)[1]
    pooled = cv.up.pooled_states.design(x, g)
    fields = latent_price.previous(x, g)[[0, 2]]
    fees = arrays[0][:, -5:] / 3
    features = [(fees**2).sum(1), fees.sum(1) ** 2]
    large = i[np.rint(fees[: len(i)].sum(1) * 1000) >= 2000]
    ref = json.loads((cv.REPORT / "state_variance.json").read_text())["totals"]
    parts = []
    totals = {}
    shifts = []
    rates = []
    for name, f, original in lin.panels(y, g, ids, base):
        food, ranked, raw, price = price_parts(name, f, x, y, g, ids, cell, digest, pooled)

        def upgrade(p):
            return cv.upgrade(dict(ranked=ranked, food_density=p), raw, price)

        np.testing.assert_allclose(upgrade(food), original, atol=1e-10, rtol=0)
        delta = np.full((2, n), np.nan)
        prob = np.full((3, len(i)), np.nan)
        key = "new" if name == "sixfold" else name
        for k, (t, q, teacher) in enumerate(signed_tariff.teachers(key, x, y, g, ids, f)):
            cv.equal(t, np.flatnonzero(f != k))
            cv.equal(q, np.flatnonzero(f == k))
            assert not np.intersect1d(g[t], g[q]).size
            delta[:, q], coefs = coupled(fields, t, y[t], teacher, q)
            shifts.append(coefs)
            train, valid = np.flatnonzero(f[i] != k), np.flatnonzero(f[i] == k)
            prob[:, valid], tau = scale_models(arrays, train, y[i[train]], valid, features)
            rates.append(tau)
        assert np.isfinite(delta).all() and np.isfinite(prob).all()
        proposed = np.tile(original, (len(NAMES) + 1, 1))
        for j, diff in enumerate(delta):
            revised = np.where(diff == 0, food, expit(logit(food) + diff))
            proposed[1 + j] = upgrade(revised)
        proposed[:, i] = 0.75 * proposed[:, i] + 0.25 * prob[[0, 0, 0, 1, 2]]
        parts.append((proposed[0], proposed[1:]))
        correct = ((proposed >= 0.5) == y).sum(1)
        assert correct[0] == ref[name]["correct"][2]
        totals[name] = dict(
            correct=correct.tolist(),
            large_correct=(((proposed[:, large] >= 0.5) == y[large]).sum(1)).tolist(),
        )
        print(name, totals[name], flush=True)

    score = cv.up.sleep_propensity.assess
    previous, _ = score(y, g, parts[:-1], NAMES)
    last, _ = score(y, g, parts[-1:], NAMES)

    def decision(main, alt):
        return (
            last[main]["net"][0] >= 9
            and last[main]["log_gain"][0] > 0
            and all(previous[main][metric][1] > 0 for metric in ("net", "log_gain"))
            and all(
                s[main][metric][0] > s[alt][metric][0]
                for s in (previous, last)
                for metric in ("net", "log_gain")
            )
        )

    report = dict(
        protocol="4edf5ddf",
        methods=["reference", *NAMES],
        totals=totals,
        large=len(large),
        order=["mean", "lower", "upper"],
        previous=previous,
        sixfold=last,
        mean_price_coefficients=dict(
            zip(("separate", "joint"), np.mean(shifts, 0).round(6).tolist(), strict=True)
        ),
        variance_min_mean_max=np.array([np.min(rates, 0), np.mean(rates, 0), np.max(rates, 0)])
        .round(6)
        .tolist(),
        variance_positive=(np.asarray(rates) > 1e-7).sum(0).tolist(),
        outer_fits=len(rates),
        advance={a: decision(a, b) for a, b in (NAMES[:2], NAMES[2:])},
        limits="Overlapping development splits. The two replacements are evaluated separately, against the same fixed blend.",
    )
    (cv.REPORT / "bill_structure.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
