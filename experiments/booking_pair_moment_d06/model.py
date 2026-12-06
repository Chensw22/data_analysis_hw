"""Supervise within-booking cross-residual products and reconcile conditional count marginals."""

from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.optimize import root, least_squares
from catboost import CatBoostRegressor


def blocks(frame, labels, prob, risk, rows, training):
    # frame includes the complete roster, rows specify only the current split.
    selection = frame.iloc[rows].copy()
    selection["own_risk"] = risk[rows]
    grouped = selection.groupby(prob[rows], sort=True)
    whole = grouped.own_risk.transform("size").to_numpy() == selection.BookingSize.to_numpy()
    selection = selection.loc[whole & (selection.BookingSize > 1)].copy()
    local = selection.index.to_numpy()
    selection.BookingSize.to_numpy(float)
    values = pd.DataFrame(
        {
            "risk": risk[local],
            "age": selection.Age,
            "asleep": (selection.CryoSleep == "True").astype(float),
            "fees": np.log1p(selection.TotalPaid),
            "missing": selection[["Age", "TotalPaid", "HomePlanet"]].isna().mean(axis=1),
        },
        index=local,
    )
    group = prob[local]
    indexed = values.groupby(group)
    sums = indexed.transform("sum")
    count = indexed.transform("count") - values.notna().astype(int)
    means = (sums - values.fillna(0)) / count.replace(0, np.nan)
    for c in means:
        selection["other_" + c] = means[c]
    # Range after omitting this member, including a zero range on two-member bookings.
    selection["other_range"] = 0.0
    positions = []
    for group_ix in selection.groupby(group, sort=True).indices.values():
        ix = group_ix[np.argsort(risk[local[group_ix]], kind="stable")]
        rr = risk[local[ix]]
        span = np.full(len(ix), rr[-1] - rr[0])
        span[0], span[-1] = rr[-1] - rr[1], rr[-2] - rr[0]
        selection.iloc[ix, selection.columns.get_loc("other_range")] = span
        positions.append(ix)
    targets, keep, shuffled = None, None, 0
    if training:
        err = labels[local] - risk[local]
        targets = np.zeros((2, len(local)))
        keep = np.ones(len(local), bool)
        rng = np.random.default_rng(62614)
        for n in sorted(set(map(len, positions))):
            ix = np.stack([v for v in positions if len(v) == n])
            p = risk[local[ix]].mean(1)
            cells = np.searchsorted(np.quantile(p, [0.2, 0.4, 0.6, 0.8]), p, side="right")
            peer = (err[ix].sum(1)[:, None] - err[ix]) / (n - 1)
            targets[0, ix] = err[ix] * peer
            for c in np.unique(cells):
                buckets = np.flatnonzero(cells == c)
                if len(buckets) == 1:
                    keep[ix[buckets[0]]] = False
                    continue
                order = rng.permutation(buckets)
                donors = np.roll(order, 1)
                assert not np.any(donors == order)
                targets[1, ix[order]] = err[ix[order]] * peer[donors]
                shuffled += len(order)
        assert keep.any()
    for c in selection.select_dtypes(include=["object", "string"]):
        selection[c] = selection[c].astype("string").fillna("__MISSING__").astype(str)
    return selection, local, positions, targets, keep, shuffled


def predict(train, y, weight, ask):
    model = CatBoostRegressor(
        iterations=220,
        depth=4,
        learning_rate=0.035,
        l2_leaf_reg=10,
        random_seed=62612,
        loss_function="RMSE",
        thread_count=1,
        allow_writing_files=False,
        verbose=False,
    )
    cats = [c for c in train if train[c].dtype == "object" or isinstance(train[c].dtype, pd.StringDtype)]
    model.fit(train, y, cat_features=cats, sample_weight=weight)
    return model.predict(ask, thread_count=1)


@lru_cache(None)
def states(n):
    z = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
    k = np.arange(n + 1, dtype=float)
    return z, z.sum(1), np.column_stack((k, k * (k - 1) / (n * (n - 1))))


def count_law(p):
    n = len(p)
    z, k, axes = states(n)
    mass = np.exp(z @ np.log(p) + (1 - z) @ np.log1p(-p))
    counts = np.bincount(k, weights=mass, minlength=n + 1)
    conditional = np.zeros((n + 1, n))
    np.add.at(conditional, k, mass[:, None] * z)
    conditional /= counts[:, None]
    np.testing.assert_allclose(counts @ conditional, p, atol=1e-12)
    return counts, conditional, axes


def project(p, delta, prepared):
    n = len(p)
    base, conditional, t = prepared
    mean, pair = base @ t
    lo = int(mean)
    lower = (lo * (lo - 1) + 2 * lo * (mean - lo)) / (n * (n - 1))
    upper = mean / n
    goal = pair + 0.25 * (np.clip(pair + delta, lower, upper) - pair)
    target = np.array([mean, goal])
    # Subtract the slope of the pair statistic near the target count for better conditioning.
    scale = np.array([[1.0, -(2 * mean - 1) / (n * (n - 1))], [0.0, 1.0]])
    x = (t - target) @ scale
    logbase = np.log(base)

    def eq(v):
        w = softmax(logbase + x @ v)
        grad = w @ x
        jac = (x.T * w) @ x - np.outer(grad, grad)
        return grad, jac

    v = root(eq, [0.0, 0.0], jac=True, tol=1e-10).x
    if np.max(abs(eq(v)[0])) > 2e-9:
        v = least_squares(
            lambda z: eq(z)[0],
            [0.0, 0.0],
            jac=lambda z: eq(z)[1],
            gtol=1e-15,
            xtol=1e-15,
            ftol=1e-15,
            max_nfev=400,
        ).x
    out = softmax(logbase + x @ v)
    np.testing.assert_allclose(out @ t, target, atol=3e-8, rtol=0)
    updated = out @ conditional
    np.testing.assert_allclose(updated.sum(), p.sum(), atol=3e-8, rtol=0)
    assert np.all((updated > 0) & (updated < 1))
    return updated, out, goal
