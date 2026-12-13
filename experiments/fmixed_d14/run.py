"""Flexible dose curves for the three personal charges on deck F.

Fit by penalized Bernoulli likelihood with one query per passenger. Compare
a common charge, independent service contributions and additive log odds.
Every panel has already been used for development.
"""

import json
import resource

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from experiments.zone_d14.run import data
from experiments.bills_d14.concentration import replication_partition
from experiments.local_d14.overlap import regional_predictions
from experiments.earth_d14.worker import TAGS, FEES, load_manifest, split
from experiments.local_d14.evaluate import ART, compare, odds

OUT = ART / "fmixed_d14"


def setup():
    ids, g, y, _, bases, views = data()
    n = len(y)
    fresh, parts = replication_partition(ids, g, n)
    _, regional = regional_predictions(ids, g, y)
    refs = {k: p[:n] for k, p in bases.items()}
    refs.update(
        test=bases["fold"][n:], fresh=fresh, strong=expit(0.4 * odds(fresh) + 0.6 * odds(regional[:n]))
    )
    splits = {k: [views[f"{k}{i}"][0] for i in range(5)] for k in bases}
    splits.update(fresh=parts, strong=parts)
    return ids, g, y, refs, splits


def design(x):
    money = x[FEES].fillna(0.0).to_numpy()
    active = x.Deck.eq("F").fillna(False).to_numpy(bool) & (money.sum(1) > 0)
    retail = money[:, 1:3]
    service = money[:, [0, 3, 4]]
    food = retail.sum(1)
    mars = x.HomePlanet.eq("Mars").fillna(False).to_numpy(float)
    age = x.Age.fillna(27.0).to_numpy()
    size = x.BookingSize.to_numpy()
    side = x.Side.eq("S").fillna(False).to_numpy(float)
    cabin = x.CabinNumber.fillna(0).to_numpy()
    basis = np.exp(-0.5 * ((cabin[:, None] - np.arange(0, 2001, 200)) / 165.0) ** 2)
    spatial = np.c_[side, side[:, None] * basis, (1.0 - side[:, None]) * basis]
    features = np.c_[
        np.ones(len(x)),
        0.6 * mars,
        0.2 * np.log(size),
        0.26 * (size == 1),
        0.25 * pd.get_dummies(x.Destination, dtype=float).to_numpy(),
        0.25 * np.exp(-0.5 * ((age[:, None] - [15, 22, 32, 45, 60]) / [5, 6, 8, 10, 12]) ** 2),
        0.35 * x[FEES].isna().to_numpy(),
        0.35 * np.log1p(food / 300.0),
        0.15 * retail / (food[:, None] + 1.0),
        0.2 * (food > 0),
        0.22 * (money > 0).sum(1),
    ]
    z = np.c_[features, 0.8 * spatial]
    b = service.sum(1)
    additive = np.c_[
        z,
        0.45 * np.log1p(b / 50.0),
        0.25 * np.log1p(service / 50.0),
        0.4 * b / (1 + b + food),
        0.36 * np.exp(-0.5 * ((np.log1p(b[:, None]) - np.arange(1, 9)) / 0.95) ** 2),
    ]
    return active, z, service, additive


def fit_additive(x, t, q, y):
    def loss(w):
        u = x[t] @ w
        return np.sum(np.logaddexp(0, u) - u * y[t]) + 0.5 * w @ w, x[t].T @ (expit(u) - y[t]) + w

    res = minimize(loss, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True, options={"maxiter": 400})
    assert res.success
    return x[q] @ res.x


def fit_curve(z, service, t, q, y):
    # The floor persists at high personal spend. Its upper asymptote adds
    # the remaining transport probability times an estimated response.
    d = z.shape[1]
    m = service.shape[1]
    data = np.log(service.clip(min=1) / 350.0)

    def compute(w, idx):
        a, b, c = w[: 3 * d].reshape(3, d)
        eta = w[3 * d : 3 * d + m]
        power = expit(w[-m:]) * 1.6 + 0.2
        v = z[idx]
        lo = expit(-2.3 + v @ a)
        hi = expit(0.4 + v @ b)
        h = (service[idx] > 0) * np.exp((data[idx] - 0.55 * (v @ c)[:, None] + 0.4 * eta) * power)
        extra = (1 - lo) * hi * np.exp(-h.sum(1))
        p = lo + extra
        return p, lo, hi, extra, h, power

    def loss(w):
        p, lo, hi, extra, h, power = compute(w, t)
        p = p.clip(1e-10, 1 - 1e-10)
        err = (p - y[t]) / (p * (1 - p))
        dc = err * extra
        mass = (dc[:, None] * h) * power
        grad = np.r_[
            z[t].T @ (err * (1 - p) * lo),
            z[t].T @ (dc * (1 - hi)),
            0.55 * z[t].T @ mass.sum(1),
            -0.4 * mass.sum(0),
            -(dc[:, None] * h * np.log(np.maximum(1e-15, h)) / power).sum(0)
            * (power - 0.2)
            * (1.8 - power)
            / 1.6,
        ]
        return 0.5 * w @ w - (y[t] @ np.log(p) + (1 - y[t]) @ np.log1p(-p)), grad + w

    res = minimize(
        loss, np.zeros(3 * d + 2 * m), method="L-BFGS-B", jac=True, options={"maxiter": 400, "ftol": 1e-11}
    )
    assert res.success
    return odds(compute(res.x, q)[0])


def inner_teacher(x, g, y, t):
    # Use a tree only for learning systematic differences between the
    # smooth model's fits to hard and out-of-booking soft labels.
    inner = np.full(len(y), np.nan)
    for train, test in GroupKFold(3, shuffle=True, random_state=20261214).split(t, groups=g[t]):
        i, j = t[train], t[test]
        assert not np.intersect1d(g[i], g[j]).size and np.isnan(inner[j]).all()
        model = CatBoostClassifier(
            iterations=160,
            depth=5,
            learning_rate=0.07,
            thread_count=1,
            random_seed=441,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(x[i], y[i])
        inner[j] = model.predict_proba(x[j], thread_count=1)[:, 1]
    assert np.isfinite(inner[t]).all()
    return inner


def predictions(ids, g, y, refs):
    frame, truth, orders, roster = load_manifest()
    for a, b in ((ids, roster), (g, orders), (y, truth)):
        np.testing.assert_array_equal(a, b)
    active, z, service, additive = design(frame)
    tree = np.c_[frame[FEES].to_numpy(), frame.TotalPaid, frame.CabinNumber, frame.Age, z]
    result = {k: np.full((6, len(p)), np.nan) for k, p in refs.items() if k != "strong"}
    for tag in TAGS:
        t, q = split(tag)
        assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
        t, q = t[active[t]], q[active[q]]
        key = "test" if tag == "full" else tag[:-1]
        idx = q - len(y) if key == "test" else q
        assert np.isnan(result[key][:, idx]).all()

        def fit(target):
            return [
                fit_curve(z, service, t, q, target),
                fit_curve(z, service.sum(1, keepdims=True), t, q, target),
                fit_additive(additive, t, q, target),
            ]

        result[key][:, idx] = np.stack(fit(y) + fit(inner_teacher(tree, g, y, t)))
    result["strong"] = result["fresh"]
    for k, p in refs.items():
        use = active[len(y) :] if k == "test" else active[: len(y)]
        np.testing.assert_array_equal(np.isfinite(result[k]).all(0), use & np.isfinite(p))
    return result


def shifts(P, base):
    single, pooled, additive, tree_single, tree_pooled, tree_additive = P
    v = odds(base)
    mean = 0.5 * (single + pooled)
    changes = dict(
        separate=single - v,
        pooled=pooled - v,
        additive=additive - v,
        average=mean - v,
        shape=mean - additive,
        dispersion=single - pooled,
        residual_separate=single - tree_single,
        residual_pooled=pooled - tree_pooled,
        residual_additive=additive - tree_additive,
        residual=mean - 0.5 * (tree_single + tree_pooled),
    )
    return {k: np.where(np.isfinite(d), 0.5 * d, 0.0) for k, d in changes.items()}


def margins(refs, pred, changes, y):
    # Agreement of the shifts versus agreement of changed hard predictions.
    # The factor 3 was chosen after inspecting margin densities. This is a
    # diagnostic only, applied to comparison baselines, never to test rows.
    stats = {}

    def flips(p, d):
        return np.isfinite(p) & ((odds(p) + d >= 0) != (p >= 0.5))

    d0 = changes["fold"]["residual"]
    main = flips(refs["fold"], d0)
    for k, p in refs.items():
        active = np.isfinite(pred[k][0])
        d = changes[k]["residual"]
        changed = flips(p, d)
        row = dict(
            active=int(active.sum()),
            near_half=int((active & (abs(p - 0.5) <= 0.1)).sum()),
            changes=int(changed.sum()),
        )
        if k not in ("fold", "test"):
            shared = changed & np.isfinite(refs["fold"])
            row.update(
                evaluable_on_main=int(shared.sum()),
                direction_matches_main=int((shared & (d * d0 > 0)).sum()),
                also_changed_on_main=int((changed & main).sum()),
            )
            sharp = expit(3 * odds(p))
            np.testing.assert_array_equal(p >= 0.5, sharp >= 0.5)
            row["triple_reference_logit"] = dict(
                near_half=int((active & (abs(sharp - 0.5) <= 0.1)).sum()),
                **compare(y, sharp, d, np.flatnonzero(active)),
            )
        stats[k] = row
    return stats


def match_margins(refs, pred, changes, y, splits):
    # Replace only confidence ranks within each query set. Match the
    # absolute-logit distribution of the additive fit to inner tree scores.
    # This check never observes training outcomes of a query booking.
    result = {}
    for k, p in refs.items():
        a = odds(p)
        delta = changes[k]["residual"].copy()
        active = np.isfinite(pred[k][0])
        for q in splits.get(k, [np.arange(len(p))]):
            u = q[active[q]]
            idx = np.argsort(np.abs(a[u]), kind="stable")
            ordered = u[idx]
            matched = np.sort(abs(pred[k][5, ordered])) * np.sign(a[ordered])
            np.testing.assert_array_equal(matched >= 0, p[ordered] >= 0.5)
            delta[ordered] += matched - a[ordered]
        if k == "test":
            result[k] = dict(changed=int(np.sum((a + delta >= 0) != (p >= 0.5))))
        else:
            result[k] = compare(y, p, delta, np.flatnonzero(active))
    return result


def run():
    ids, g, y, refs, splits = setup()
    pred = predictions(ids, g, y, refs)
    changes = {k: shifts(pred[k], v) for k, v in refs.items()}
    test = refs["test"]
    seen = np.zeros(len(test), bool)
    first15 = sorted(csv for csv in (ART / "local_d14/shortlist").glob("*.csv") if int(csv.name[:2]) <= 15)
    assert len(first15) == 15
    for csv in first15:
        df = pd.read_csv(csv)
        np.testing.assert_array_equal(df.PassengerId, ids[len(y) :])
        seen |= df.Transported.to_numpy() != (test >= 0.5)
    common = np.isfinite(refs["fold"]) & np.logical_and.reduce(
        [(refs[k] >= 0.5) != y for k in ("fold", "alt", "fresh")]
    )
    results = {"residual_margins": margins(refs, pred, changes, y)}
    results["matched_residual"] = match_margins(refs, pred, changes, y, splits)
    OUT.mkdir(exist_ok=True)
    for name, shift in changes["test"].items():
        flip = (odds(test) + shift >= 0) != (test >= 0.5)
        row = dict(changed=int(flip.sum()), novel=int((flip & ~seen).sum()))
        for k, blocks in splits.items():
            p = refs[k]
            q = np.flatnonzero(np.isfinite(pred[k][0]))
            d = changes[k][name]
            r = compare(y, p, d, q)
            r["by_fold"] = [compare(y, p, d, i)["net"] for i in blocks]
            assert sum(r["by_fold"]) == r["net"]
            row[k] = r
        row["common_fixed"] = compare(y, refs["fold"], changes["fold"][name], np.flatnonzero(common))["fixed"]
        results[name] = row
        print(name, *(row[k]["net"] for k in splits), row["changed"])
        if row["changed"] and all(row[k]["net"] > 0 and row[k]["log_gain"] > 0 for k in splits):
            np.savez_compressed(
                OUT / f"{name}.npz", ids=ids[len(y) :], delta=shift, **{k: changes[k][name] for k in splits}
            )
    (OUT / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, "MiB")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
