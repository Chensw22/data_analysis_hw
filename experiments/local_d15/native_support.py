"""Challenge prospective downgrades with classifiers trained directly on the available context."""

import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from experiments.local_d15 import age_information as ai, extended_vote as vote, nonpayer_context as nc

fs, cv, aa, ta, ps = ai.fs, ai.cv, ai.aa, ai.ta, ai.ps
PROTOCOL = "690f0609"
SEED = 20270330
NAMES = ("all", "three", "mean", "strong", "global", "regional")


def models(X, y):
    a = aa.CatBoostClassifier(
        iterations=160,
        depth=5,
        learning_rate=0.07,
        random_seed=441,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    yield a.fit(X, y)
    yield HistGradientBoostingClassifier(
        max_iter=160,
        max_leaf_nodes=16,
        learning_rate=0.07,
        l2_regularization=3.0,
        early_stopping=False,
        random_state=441,
    ).fit(X, y)


def predict(design, g, cell, t, q, y):
    X, col, post = design
    assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
    assert (cell[q] == 4).all()
    missing = np.isnan(X[q, col])
    grid = np.arange(80)
    A = np.repeat(X[q[missing]], 80, axis=0)
    A[:, col] = np.tile(grid, missing.sum())
    branches = []
    for scope in [t, t[cell[t] == 4]]:
        age = X[scope, col]
        freq = np.bincount(age[np.isfinite(age)].astype(int), minlength=80)
        W = ta.normalize(freq * (ta.band(grid) == np.arange(5)[:, None]))
        for j, model in enumerate(models(X[scope], y[scope])):
            kw = dict(thread_count=1) if j == 0 else {}
            v = model.predict_proba(np.vstack([X[q], A]), **kw)[:, 1]
            x = v[: len(q)].copy()
            if missing.any():
                x[missing] = (post[q[missing]] * (v[len(q) :].reshape(-1, 80) @ W.T)).sum(1)
            branches.append(x)
    bank = np.array(branches)
    assert ((bank > 0) & (bank < 1)).all()
    return bank


def rules(p):
    yes = p >= 0.5
    return np.stack(
        [yes.all(0), yes.sum(0) >= 3, p.mean(0) >= 0.5, (p >= 0.6).all(0), yes[:2].all(0), yes[2:].all(0)]
    )


def intervals(unit, d):
    _, inv = np.unique(unit, return_inverse=True)
    a = np.stack([np.bincount(inv, weights=v) for v in d], axis=1)
    values, freq = np.unique(a, axis=0, return_counts=True)
    cv.equal(freq @ values, d.sum(1))
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(len(a), freq / freq.sum(), 10000) @ values
    return np.quantile(draws, [0.025, 0.975], axis=0).T.tolist()


def score(who, labels, f, groups, marks):
    d = (marks & who) * (2 * labels - 1)
    orders = intervals(groups, d)
    blocks = intervals((groups - 1) // 128, d)
    out = {}
    for j, name in enumerate(NAMES):
        folds = np.bincount(f, weights=d[j], minlength=5).astype(int)
        assert folds.sum() == d[j].sum()
        out[name] = dict(
            cancelled=int((d[j] != 0).sum()),
            fixed=int((d[j] > 0).sum()),
            harmed=int((d[j] < 0).sum()),
            net=int(d[j].sum()),
            folds=folds.tolist(),
            orders=orders[j],
            blocks=blocks[j],
        )
    return out


def checked(key, n, ids, best):
    packet = fs.rb.report(key)["packet"]
    source = vote.ROOT / packet["file"]
    assert vote.me.sha(source) == packet["sha256"]
    frame = pd.read_csv(source)
    cv.equal(ids, frame.PassengerId)
    pred = frame.Transported.to_numpy(bool)
    cv.equal((pred != best).sum(), n)
    assert not np.any(pred & ~best)
    return best & ~pred


def run():
    args, cell, _ = vote.stage.roster()
    x, y, g, ids = args
    n = len(y)
    idx, fold, extra, down, proxy, _, _ = vote.held(args, cell, False)
    use = down & proxy
    truth = y[idx].astype(int)
    previous = fs.rb.report("extended_full")["details"]["total"]
    cv.equal([len(idx), down.sum(), use.sum(), truth[use].sum()], [1777, 249, 186, 61])
    cv.equal(np.bincount(fold, weights=use * (1 - 2 * truth)), previous["fold"])
    sources = {}
    p = ai.priors(args, cell, sources)[0]
    X, col = aa.design(x, g)
    info = nc.inputs(x, g, ids)[1][2].iloc[:, 15:]
    assert info.shape == (len(g), 10)
    design = np.column_stack([X, info.to_numpy(float)]), col, p
    order, proba = fs.rb.fr.four_choice.scored()
    best = proba >= 0.5
    cv.equal(order, ids[n:])
    initial = checked("extended_full", 75, order, best)
    original = checked("location_veto", 74, order, best)
    assert not (original & ~initial).any()
    target = np.flatnonzero(cell[n:] == 4) + n
    focus = target[initial[target - n]]
    cv.equal(len(focus), 75)
    current = original[focus - n]
    bank = np.full((4, len(idx)), np.nan)
    reduced = []
    for k, t, q, other in vote.me.plans(ids[:n]):
        held = fold == k
        cv.equal(np.sort(idx[held]), np.intersect1d(np.r_[q, other], idx))
        out = predict(design, g, cell, t, np.r_[idx[held], focus], y)
        bank[:, held] = out[:, : held.sum()]
        reduced.append(rules(out[:, held.sum() :]))
        print(k, held.sum(), (bank[:, held] >= 0.5).sum(1), flush=True)
    assert np.isfinite(bank).all()
    test = predict(design, g, cell, np.arange(n), target, y)
    marks = rules(bank)
    table = {
        label: score(active, truth, fold, g[idx], marks)
        for label, active in (
            ("proxy", use),
            ("down", down),
            ("excluded", down & ~use),
            ("additional", use & extra),
        )
    }
    fit = test[:, initial[target - n]]
    veto = rules(fit)
    stability = np.stack(reduced).sum(0)
    formal = {}
    for j, key in enumerate(NAMES):
        hits = veto[j] & current
        formal[key] = dict(
            old=int(veto[j].sum()),
            active=int(hits.sum()),
            repeats=np.bincount(stability[j, hits], minlength=6).tolist(),
        )
    main = table["proxy"]["all"]
    hits = veto[0] & current
    keep = (
        min(main["orders"][0], main["blocks"][0]) > 0
        and min(main["folds"]) >= 0
        and table["down"]["all"]["net"] > 0
        and hits.any()
        and (stability[0, hits] >= 4).all()
    )
    revise = best & ~original
    revise[focus[hits] - n] = True
    cv.equal(np.sum(best != revise), 74 - hits.sum())
    packet = vote.kv.archive(
        order, revise, bool(keep), output=vote.OUT.parent / PROTOCOL / "native_support.csv"
    )
    scores = dict(
        train=np.bincount((bank[:, use] >= 0.5).sum(0), minlength=5).tolist(),
        train_positive=np.bincount((bank[:, use & (truth == 1)] >= 0.5).sum(0), minlength=5).tolist(),
        test=np.bincount((fit[:, current] >= 0.5).sum(0), minlength=5).tolist(),
    )
    result = dict(
        protocol=PROTOCOL,
        seed=SEED,
        sources=sources,
        features=info.columns.tolist(),
        classifiers=["global_cat", "global_hist", "earth_zero_cat", "earth_zero_hist"],
        correct=((bank >= 0.5) == truth).sum(1).tolist(),
        original=previous,
        results=table,
        votes=scores,
        formal=formal,
        packet=packet,
        advance=packet["saved"],
        limits="Historical votes are approximate. Cancellation metrics are changes relative to the proxy downgrade. No test outcomes or uploads.",
    )
    print(main, formal, scores, flush=True)
    (cv.REPORT / "native_support.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
