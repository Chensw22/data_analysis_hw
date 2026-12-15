"""Recalibrate within-band and between-band age information on inner booking predictions."""

import json
import numpy as np
from scipy.special import logit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from experiments.local_d15 import absent_ages as aa

fs, ps, cv, tr, ta = aa.fs, aa.ps, aa.cv, aa.tr, aa.ta
PROTOCOL = "eefd3fdb"
NAMES = ("joint", "known", "exact", "band", "missing", "solo_missing", "zero", "paid", "full")


def priors(args, cell, sources):
    x, y, g, ids = args
    known, missing, post, _ = aa.posteriors(args, cell, sources)
    p = post[0].copy()
    people, groups, _, size, h, f, b, n = ta.visible()
    cv.equal(people, ids)
    cv.equal(groups, g)
    solo = size == 1
    inferred = np.select([x.Deck.isin(["F", "G"]), x.Deck.isin(["D", "E"])], [0, 1], 2)
    h = np.where((h < 0) & solo, inferred, h)
    status = np.select(
        [cell < 4, *[x.CryoSleep.eq(v).fillna(False).to_numpy(bool) for v in ("True", "False")]], [0, 1, 2], 3
    )
    key = h * 4 + status
    prior = np.full_like(p, np.nan)
    for k in range(5):
        t = np.flatnonzero(solo & (b < 5) & (f != k))
        q = np.flatnonzero(solo & (f == k))
        assert not np.intersect1d(g[t], g[q]).size
        prior[q] = ta.normalize(np.bincount(h[t] * 5 + b[t], minlength=15).reshape(3, 5) + 0.5)[h[q]]
        p[q] = ta.normalize(np.bincount(key[t] * 5 + b[t], minlength=60).reshape(12, 5) + 0.5)[key[q]]
    live = solo | known | missing
    cv.equal(live, np.isfinite(p).all(1))
    np.testing.assert_allclose(p[live].sum(1), 1, rtol=0, atol=1e-12)

    def count(test):
        i = np.flatnonzero(solo & (b < 5) & ((np.arange(len(g)) >= n) == test))
        return dict(
            n=len(i),
            home=int((prior[i].argmax(1) == b[i]).sum()),
            status=int((p[i].argmax(1) == b[i]).sum()),
            log_gain=round(float(np.log(p[i, b[i]] / prior[i, b[i]]).sum()), 5),
        )

    info = dict(train=count(False), test=count(True))
    for key, a in (
        ("known", live & (b < 5)),
        ("all_missing", live & (b == 5)),
        ("solo_missing", solo & (b == 5)),
        ("inactive", ~live),
    ):
        info[key] = [int(a[:n].sum()), int(a[n:].sum())]
    return p, live, solo, b, info


def evaluate_tree(X, col, g, t, q, y, post, check):
    assert len(y) == len(t) and not np.intersect1d(g[t], g[q]).size
    tree = aa.CatBoostClassifier(
        iterations=160,
        depth=5,
        learning_rate=0.07,
        random_seed=441,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    tree.fit(X[t], y)
    # Values separated by no tree threshold give identical predictions.
    grid = np.arange(80)
    borders = tree.get_borders()[col]
    _, index, code = np.unique(
        np.searchsorted(borders, grid, side="left"), return_index=True, return_inverse=True
    )
    age = X[t, col]
    freq = np.bincount(age[np.isfinite(age)].astype(int), minlength=80)
    W = ta.normalize(freq * (np.arange(5)[:, None] == ta.band(grid)))
    comp = W @ np.eye(len(index))[code]
    result = np.empty((len(q), 3))
    for start in range(0, len(q), 512):
        idx = q[start : start + 512]
        obs = X[idx, col]
        levels = np.r_[index, np.nan]
        data = np.tile(X[idx], (len(levels), 1))
        data[:, col] = np.repeat(levels, len(idx))
        val = tree.predict_proba(data, thread_count=1)[:, 1].reshape(len(levels), len(idx)).T
        bands = val[:, :-1] @ comp.T
        avg = (bands * post[idx]).sum(1)
        sel = np.where(np.isfinite(obs), code[np.nan_to_num(obs).astype(int)], len(index))
        best = val[np.arange(len(idx)), sel]
        cut = ta.band(obs)
        same = np.column_stack((bands, avg))[np.arange(len(idx)), cut]
        if check and start == 0:
            direct = tree.predict_proba(X[idx], thread_count=1)[:, 1]
            np.testing.assert_allclose(best, direct, rtol=0, atol=1e-12)
            batch = np.repeat(X[idx[:3]], len(grid), axis=0)
            batch[:, col] = np.tile(grid, min(3, len(idx)))
            brute = tree.predict_proba(batch, thread_count=1)[:, 1].reshape(-1, 80)
            np.testing.assert_allclose(brute @ W.T, bands[:3], rtol=0, atol=1e-12)
        result[start : start + len(idx)] = np.c_[best, same, avg]
    assert ((result > 0) & (result < 1)).all()
    return result


def learn(X, col, g, t, y, post, valid, pay, check):
    bank = np.full((len(t), 3), np.nan)
    split = GroupKFold(3, shuffle=True, random_state=20261214)
    for a, b in split.split(t, groups=g[t]):
        query = b[valid[t[b]]]
        bank[query] = evaluate_tree(X, col, g, t[a], t[query], y[a], post, check)
    rows = np.flatnonzero(valid[t])
    cv.equal(np.isfinite(bank).all(1), valid[t])
    fields = -np.diff(logit(bank[rows]), axis=1)
    coefs = []
    for paid in (False, True):
        i = pay[t[rows]] == paid
        raw = bank[rows[i], 0]
        w = tr.fit(fields[i], y[rows[i]], raw)
        if check:
            grad = fields[i].T @ ((raw * (1 - raw)) * (fields[i] @ w) - (y[rows[i]] - raw)) + 16 * w
            np.testing.assert_allclose(grad, 0, atol=1.0e-10, rtol=0)
        coefs.append(w)
    return np.stack(coefs)


def predict(design, cell, y, g, r, plans, check=False):
    X, col, p, live, solo, b = design
    pay = cell < 4
    valid = live & (b != 5)
    out = np.tile(r, (len(NAMES), 1))
    fits = []
    for t, query in plans:
        assert t.max() < len(y) and not np.intersect1d(g[t], g[query]).size
        q = query[live[query]]
        w = learn(X, col, g, t, y[t], p, valid, pay, check)
        fits.append(w)
        raw = evaluate_tree(X, col, g, t, q, y[t], p, check)
        diff = -np.diff(logit(raw), axis=1)
        amount = 0.5 * diff * w[pay[q].astype(int)]
        fine, band = np.where(valid[q, None], amount, 0).T
        miss = np.where(~valid[q], -diff.sum(1), 0.0)
        new = fine + band + miss
        delta = np.stack(
            [
                new,
                fine + band,
                fine,
                band,
                miss,
                miss * solo[q],
                new * ~pay[q],
                new * pay[q],
                2 * (fine + band) + miss,
            ]
        )
        cv.equal(delta[6] + delta[7], new)
        out[:, q] = tr.shift(r[q], delta)
        check = False
    assert ((out > 0) & (out < 1)).all()
    return out, np.array(fits).round(6).tolist()


def run():
    args, cell, panels, folds, ref, sources, z = fs.references()
    x, y, g, ids = args
    n = len(y)
    p, live, solo, b, aux = priors(args, cell, sources)
    X, col = aa.design(x, g)
    design = X, col, p, live, solo, b
    print(aux, flush=True)
    old = fs.rb.report("absent_ages")["order"]["full"]
    fits = {}
    parts = []
    for j, (name, f, r) in enumerate(zip(panels, folds, ref, strict=True)):
        plans = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f)]
        pred, fits[name] = predict(design, cell, y, g, r, plans, j == 0)
        multi = ps.po.paired(y, ~solo[:n], r, pred[4])
        cv.equal([multi["fixed"], multi["harmed"]], [old["fixed"][j], old["harmed"][j]])
        assert abs(multi["log_gain"] - old["by_split_log_gain"][j]) < 0.00006
        parts.append((r, pred))
        print(
            name, ps.po.paired(y, slice(None), r, pred[0]), np.mean(fits[name], axis=0).round(4), flush=True
        )
    r = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    test, fits["formal"] = predict(design, cell, y, g, r, [(np.arange(n), np.arange(n, len(g)))])
    result = tr.assess(args, cell, panels, folds, ref, z, parts, NAMES)
    result.update(
        protocol=PROTOCOL,
        panels=panels,
        methods=NAMES,
        sources=sources,
        age=aux,
        coefficients=fits,
        formal=tr.formal(r[n:], test[:, n:], z),
        limits="Tree age effects estimated within each training fold. Known ages are calibration targets only for the age prior diagnostic. Test labels unavailable.",
    )
    print(result["formal"], flush=True)
    (cv.REPORT / "age_information.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
