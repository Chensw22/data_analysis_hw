"""Check whether a missing-age response is stable when tree handling of blanks changes."""

import json
import numpy as np
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from experiments.local_d15 import age_information as ai

fs, ps, cv, tr, ta, aa = ai.fs, ai.ps, ai.cv, ai.tr, ai.ta, ai.aa
PROTOCOL = "0ece6a1b"
TREES = ("low", "high", "masked", "hist")
NAMES = ("average", *TREES, "pair", "agree", "zero")


def train(X, col, t, y):
    assert len(t) == len(y)
    options = dict(
        iterations=160,
        depth=5,
        learning_rate=0.07,
        random_seed=441,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    for kw in ({}, {"per_float_feature_quantization": [f"{col}:nan_mode=Max"]}):
        tree = aa.CatBoostClassifier(**options, **kw)
        tree.fit(X[t], y)
        if kw:
            line = tree.get_all_params()["per_float_feature_quantization"][0]
            assert line.startswith(str(col) + ":") and "nan_mode=Max" in line
        yield tree
    alt = X[t].copy()
    alt[:, col] = np.nan
    augmented = aa.CatBoostClassifier(**options)
    augmented.fit(np.vstack([X[t], alt]), np.tile(y, 2), sample_weight=np.repeat([0.9, 0.1], len(t)))
    yield augmented
    yield HistGradientBoostingClassifier(
        max_iter=160,
        max_leaf_nodes=16,
        learning_rate=0.07,
        l2_regularization=3.0,
        early_stopping=False,
        random_state=441,
    ).fit(X[t], y)


def changes(design, g, cell, t, q, y, simulate):
    X, col, p, b = design
    assert not np.intersect1d(g[t], g[q]).size
    ask = q if simulate else q[b[q] == 5]
    a = X[t, col]
    freq = np.bincount(a[np.isfinite(a)].astype(int), minlength=80)
    grid = np.arange(80)
    W = ta.normalize(freq * (ta.band(grid) == np.arange(5)[:, None]))
    out = np.full((4, 2, len(ask)), np.nan)
    for j, model in enumerate(train(X, col, t, y)):
        # A column of zeros in the posterior denotes no visible example at that age.
        for start in range(0, len(ask), 256):
            loc = slice(start, start + 256)
            i = ask[loc]
            data = np.repeat(X[i], 81, axis=0)
            data[:, col] = np.tile(np.r_[np.nan, grid], len(i))
            kw = dict(thread_count=1) if j < 3 else {}
            s = model.predict_proba(data, **kw)[:, 1].reshape(len(i), 81)
            post = p[i] @ W
            avg = (post * s[:, 1:]).sum(1)
            if start == 0:
                other = np.einsum("ij,ij->i", s[:, 1:] @ W.T, p[i])
                np.testing.assert_allclose(avg, other, atol=1e-12, rtol=0)
                blank = X[i].copy()
                blank[:, col] = np.nan
                np.testing.assert_allclose(
                    s[:, 0], model.predict_proba(blank, **kw)[:, 1], atol=1e-12, rtol=0
                )
            out[j, :, loc] = np.stack([s[:, 0], avg])
    assert ((out > 0) & (out < 1)).all()
    delta = logit(out[:, 1]) - logit(out[:, 0])
    mean = delta.mean(0)
    same = np.all(delta > 0, axis=0) | np.all(delta < 0, axis=0)
    effects = np.vstack([mean, delta, delta[:2].mean(0), same * mean, mean * (cell[ask] >= 4)])
    return ask, out, effects


def panel(design, cell, g, y, r, plans, simulate=False):
    _, _, p, b = design
    flag = b == 5
    out = np.tile(r, (len(NAMES), 1))
    native = np.full((4, 2, len(r)), np.nan)
    for t, q in plans:
        assert t.max() < len(y)
        q = q[np.isfinite(p[q, 0])]
        ix, raw, delta = changes(design, g, cell, t, q, y[t], simulate)
        assert np.isnan(native[:, :, ix]).all()
        native[:, :, ix] = raw
        change = ix[flag[ix]]
        out[:, change] = tr.shift(r[change], delta[:, flag[ix]])
    assert (out[:, ~flag[: len(r)]] == r[~flag[: len(r)]]).all()
    return out, native


def diagnostic(y, raw, idx):
    assert np.isfinite(raw[:, :, idx]).all()
    return {name: ps.po.paired(y, idx, *a) for name, a in zip(TREES, raw, strict=True)}


def run():
    args, cell, panels, folds, ref, sources, z = fs.references()
    x, y, g, ids = args
    n = len(y)
    p, live, solo, b, _ = ai.priors(args, cell, sources)
    X, col = aa.design(x, g)
    design = X, col, p, b
    previous = fs.rb.report("age_information")
    assert previous["protocol"] == ai.PROTOCOL
    row = previous["order"]["missing"]
    parts = []
    diagnostics = {}
    for j, (key, f, r) in enumerate(zip(panels, folds, ref, strict=True)):
        plans = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f)]
        out, raw = panel(design, cell, g, y, r, plans, key == "aligned")
        paired = ps.po.paired(y, slice(None), r, out[1])
        cv.equal([paired["fixed"], paired["harmed"]], [row["fixed"][j], row["harmed"][j]])
        assert abs(paired["log_gain"] - row["by_split_log_gain"][j]) < 0.00006
        if key == "aligned":
            diagnostics["artificial"] = diagnostic(y, raw, live[:n] & (b[:n] != 5))
        diagnostics[key] = diagnostic(y, raw, b[:n] == 5)
        parts.append((r, out))
        print(key, ps.po.paired(y, slice(None), r, out[0]), flush=True)
    result = tr.assess(args, cell, panels, folds, ref, z, parts, NAMES)
    r = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    pred, raw = panel(design, cell, g, y, r, [(np.arange(n), np.arange(n, len(g)))])
    test = tr.formal(r[n:], pred[:, n:], z)
    for key in tuple(test):
        cv.equal(test[key][1], previous["formal"][key][4])
    hit = pred[:, n:] >= 0.5
    prior = r[n:] >= 0.5
    move = hit != prior
    novel = move & (hit != z["best"])
    focus = np.flatnonzero(move[0] | move[1])
    test.update(
        covered=len(focus),
        solo=solo[n + focus].tolist(),
        cell=cell[n + focus].tolist(),
        before=r[n + focus].round(7).tolist(),
        after=pred[:, n + focus].round(7).tolist(),
        new_votes=novel[:, focus].sum(1).tolist(),
        support=move[1:5, focus].sum(0).tolist(),
        native=raw[:, :, n + focus].round(7).tolist(),
    )
    supported = novel[0].any() and move[1:5, novel[0]].all()
    result.update(
        protocol=PROTOCOL,
        panels=panels,
        methods=NAMES,
        trees=TREES,
        sources=sources,
        formal=test,
        diagnostics=diagnostics,
        advance=bool(result["advance"] and supported),
        limits="Actual missing ages only. Artificial masking reported separately. Models reuse the same training data. No test labels.",
    )
    print(test, flush=True)
    (cv.REPORT / "age_routing.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
