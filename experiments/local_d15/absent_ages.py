"""Marginalize age when a companion is visible, using registration fields only for age inference."""

import json
import numpy as np
from catboost import CatBoostClassifier
from scipy.special import logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import ticket_response as tr

fs, ps, cv, ta, be = tr.fs, tr.ps, tr.cv, tr.ta, tr.be
PROTOCOL = "34490d98"
NAMES = ("ordered_state", "full", "slot_state", "ordered", "source_state")
AGE = ("ordered_state", "slot_state", "ordered", "source_state")
STATUS = ("paid", "sleep", "awake", "unknown")


def posteriors(args, cell, sources):
    x, _, g, ids = args
    live = tr.evidence(args, sources)[0]
    with np.load(ta.CACHE) as a:
        slot, source, _, _, ordered = a["p"]
    people, groups, _, size, home, fold, b, n = ta.visible()
    cv.equal(ids, people)
    cv.equal(g, groups)
    cv.equal(live, (home >= 0) & (size > 1))
    cv.equal(b, ta.band(x.Age.to_numpy(float)))
    state = np.select(
        [cell < 4, *[x.CryoSleep.eq(v).fillna(False).to_numpy(bool) for v in ("True", "False")]], [0, 1, 2], 3
    )
    known = live & (b < 5)
    missing = live & ~known
    cv.equal([missing[:n].sum(), missing[n:].sum()], [82, 46])
    factors = np.full((len(g), 5), np.nan)
    for h in range(3):
        for k in range(5):
            t = np.flatnonzero(known & (home == h) & (fold != k))
            q = np.flatnonzero(live & (home == h) & (fold == k))
            assert not np.intersect1d(g[t], g[q]).size
            freq = np.bincount(4 * b[t] + state[t], minlength=20).reshape(5, 4) + 0.5
            factors[q] = ta.normalize(freq).T[state[q]]
    post = np.stack(
        [
            ta.normalize(ordered * factors),
            ta.normalize(slot * factors),
            ordered,
            ta.normalize(source * factors),
        ]
    )
    assert (post[:, live] > 0).all()
    np.testing.assert_allclose(post[:, live].sum(2), 1, rtol=0, atol=1e-12)
    idx = np.flatnonzero(known)
    pred = post[:, idx].argmax(2) == b[idx]
    ll = np.log(post[:, idx, b[idx]])

    def score(w):
        return dict(
            n=round(float(w.sum()), 5),
            correct=(pred @ w.astype(float)).round(4).tolist(),
            log_gain_vs_slot=((ll - ll[1]) @ w.astype(float)).round(5).tolist(),
        )

    scores = dict(all=score(np.ones(len(idx))), train=score(idx < n), test=score(idx >= n))
    scores.update({name: score(state[idx] == j) for j, name in enumerate(STATUS)})
    details = {}
    for label, mask in (("train", np.arange(len(g)) < n), ("test", np.arange(len(g)) >= n)):
        key = 4 * home + state
        total = np.bincount(key[mask & missing], minlength=12)
        seen = np.bincount(key[idx], minlength=12)
        assert (seen[total > 0] > 0).all()
        weights = total[key[idx]] / seen[key[idx]]
        np.testing.assert_allclose(weights.sum(), total.sum())
        scores["weighted_" + label] = score(weights)
        details[label] = total.reshape(3, 4).tolist()
    return known, missing, post, dict(order=AGE, age=scores, missing=details, statuses=STATUS)


def design(x, g):
    raw = be.inputs(x, g)[0]
    masked = be.inputs(x.assign(Age=np.nan), g)[0]
    col = np.flatnonzero(~np.isclose(raw, masked, equal_nan=True).all(axis=0))
    assert len(col) == 1
    cv.equal(raw[:, col[0]], x.Age.to_numpy(float))
    return np.c_[raw, x.CabinNumber, x.Side.eq("S").fillna(False).to_numpy(float)], int(col[0])


def integrate(X, col, p, t, q, labels, check):
    tree = CatBoostClassifier(
        iterations=160,
        depth=5,
        learning_rate=0.07,
        thread_count=1,
        random_seed=441,
        verbose=False,
        allow_writing_files=False,
    )
    tree.fit(X[t], labels)
    age = X[t, col]
    grid = np.arange(80)
    observed = age[np.isfinite(age)].astype(int)
    freq = np.bincount(observed, minlength=80)
    weight = ta.normalize(freq * (np.arange(5)[:, None] == ta.band(grid)))
    # Query every age and the missing value, irrespective of the passenger's own recorded age.
    Q = np.repeat(X[q], 81, axis=0)
    Q[:, col] = np.tile(np.r_[np.nan, grid], len(q))
    raw = tree.predict_proba(Q, thread_count=1)[:, 1].reshape(len(q), 81)
    pred = np.einsum("ij,kij->ki", raw[:, 1:] @ weight.T, p[:, q])
    if check:
        j = 0
        direct = 0.0
        for b in range(5):
            m = observed[ta.band(observed) == b]
            direct += p[0, q[j], b] * raw[j, m + 1].mean()
        np.testing.assert_allclose(direct, pred[0, j], rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            raw[:, 0], tree.predict_proba(Q[::81], thread_count=1)[:, 1], rtol=0, atol=1e-12
        )
    return np.vstack([raw[:, 0], pred])


def apply(design, post, known, missing, y, g, r, plans, check=False):
    X, col = design
    dev = len(r) == len(y)
    mask = known | missing if dev else missing
    raw = np.full((5, len(r)), np.nan)
    for t, query in plans:
        q = query[mask[query]]
        assert t.max() < len(y) and not np.intersect1d(g[t], g[query]).size
        assert np.isnan(raw[:, q]).all()
        raw[:, q] = integrate(X, col, post, t, q, y[t], check)
        check = False
    d = np.arange(len(r))
    take = mask[: len(r)] & ((d < len(y)) if dev else (d >= len(y)))
    cv.equal(np.isfinite(raw).all(0), take)
    assert ((raw[:, take] > 0) & (raw[:, take] < 1)).all()
    active = np.flatnonzero(take & missing[: len(r)])
    out = np.tile(r, (len(NAMES), 1))
    change = 0.5 * (logit(raw[1:, active]) - logit(raw[0, active]))
    out[:, active] = tr.shift(r[active], np.vstack([change[0], 2 * change[0], change[1:]]))
    assert (out[:, ~missing[: len(r)]] == r[~missing[: len(r)]]).all()
    return out, raw


def run():
    args, cell, panels, folds, ref, sources, z = fs.references()
    x, y, g, ids = args
    n = len(y)
    known, missing, post, aux = posteriors(args, cell, sources)
    print(aux, flush=True)
    X = design(x, g)
    parts = []
    masked = {}
    count = known[:n]
    for j, (name, f, r) in enumerate(zip(panels, folds, ref, strict=True)):
        plans = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f)]
        out, raw = apply(X, post, known, missing, y, g, r, plans, j == 0)
        parts.append((r, out))
        masked[name] = {
            key: ps.po.paired(y, count, raw[i], raw[1])
            for i, key in ((0, "blank"), (2, "slot_state"), (3, "ordered"), (4, "source_state"))
        }
        print(name, ps.po.paired(y, slice(None), r, out[0]), masked[name]["blank"], flush=True)
    r = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    pred, _ = apply(X, post, known, missing, y, g, r, [(np.arange(n), np.arange(n, len(g)))])
    stats = tr.assess(args, cell, panels, folds, ref, z, parts, NAMES)
    check = all(m[k]["log_gain"] > 0 for m in masked.values() for k in ("blank", "slot_state"))
    stats.update(
        protocol=PROTOCOL,
        methods=NAMES,
        panels=panels,
        sources=sources,
        masked=masked,
        masked_positive=check,
        auxiliary=aux,
        advance=stats["advance"] and check,
        eligible=dict(
            known_train=int(known[:n].sum()),
            missing_train=int(missing[:n].sum()),
            missing_test=int(missing[n:].sum()),
            shared=int((missing[:n] & ((ref >= 0.5) != y).all(0)).sum()),
        ),
        formal=tr.formal(r[n:], pred[:, n:], z),
        limits="Age estimates use registration data only. Artificial masks are diagnostic. Only actual missing ages can change the predictions. Formal rows are unscored.",
    )
    (cv.REPORT / "absent_ages.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
