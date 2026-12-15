"""Meet the previously observed age controls on disjoint branches, and audit their overlap."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import absent_ages as aa, ticket_pool as audit

fs, ps, cv, nr, tp, be, tr = audit.fs, audit.ps, audit.cv, audit.nr, audit.tp, audit.be, aa.tr
PROTOCOL = "e65adfc4"
NAMES = ("split_peers", "split_paid", "add_peers", "add_paid")


def adjust(X, col, post, g, y, t, q):
    assert max(t) < len(y) and not np.intersect1d(g[t], g[q]).size
    model = aa.CatBoostClassifier(
        iterations=160,
        depth=5,
        learning_rate=0.07,
        thread_count=1,
        random_seed=441,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(X[t], y[t])
    freq = np.bincount(X[t, col][np.isfinite(X[t, col])].astype(int), minlength=80)
    grid = np.flatnonzero(freq)
    bands = aa.ta.band(grid)
    total = np.bincount(bands, weights=freq[grid])
    weight = post[q][:, bands] * freq[grid] / total[bands]
    np.testing.assert_allclose(weight.sum(1), 1, atol=1e-12, rtol=0)
    assert np.isnan(X[q, col]).all()
    ask = np.tile(X[q], (len(grid) + 1, 1))
    ask[len(q) :, col] = np.repeat(grid, len(q))
    p = model.predict_proba(ask, thread_count=1)[:, 1].reshape(len(grid) + 1, len(q))
    a = p[0]
    b = (weight * p[1:].T).sum(1)
    return (b * (1 - a)) / (a * (1 - b))


def combine(base, variants, missing, ratio):
    def update(p):
        return p * ratio / (1 - p + p * ratio)

    absent = update(base)
    split = np.where(missing, absent, variants)
    added = update(variants)
    assert np.all(split[..., ~missing] == added[..., ~missing])
    return np.concatenate([base[None], variants, absent[None], split, added])


def formal(args, z, cell, D, post, missing, sources):
    x, y, g, ids = args
    n = len(y)
    t, q = np.arange(n), np.arange(n, len(g))
    r = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    base = r.copy()
    pay = ps.lin.design(x, g, ids)[0]
    i = pay[pay >= n]
    j = np.searchsorted(z["rows"], i)
    cv.equal(i, z["rows"][j])
    values = z["full"][1][:, j]
    lo, hi, _, native = values
    base[i] = np.minimum(
        hi,
        np.maximum(
            np.where(cell[i] == 1, lo, 0), z["base"][1, i] + 0.25 * (tp.independent(values)[3] - native)
        ),
    ).clip(1e-12, 1 - 1e-12)
    expected = fs.rb.report("threshold_dependence")["formal"]
    for key, v in tr.formal(r[n:], base[None, n:], z).items():
        cv.equal(v[0], expected[key][3])
    designs = tr.evidence(args, sources)[1]
    pred, _ = tr.predict((D[0], designs), [(t, q)], cell, y, g, base)
    variants = pred[[1, 4], n:]
    ratio = np.ones(len(g))
    ix = q[missing[q]]
    ratio[ix] = adjust(*D, post, g, y, t, ix)
    bank = combine(base[q], variants, missing[q], ratio[q])
    return dict(
        vs_threshold=tr.formal(base[q], bank[4:], z),
        vs_reference=tr.formal(r[q], bank[4:], z),
        no_label=True,
        changed_missing=((bank[4:, missing[q]] >= 0.5) != (base[ix] >= 0.5)).sum(1).tolist(),
    )


def run():
    args, cell, panels, folds, ref, sources, z = fs.references()
    x, y, g, ids = args
    n = len(y)
    old = fs.rb.report("ticket_response")
    missing_eval = fs.rb.report("absent_ages")
    assert missing_eval["protocol"] == aa.PROTOCOL and old["protocol"] == tr.PROTOCOL
    base = tp.recalculate(args, cell, panels, folds, ref, z, fs.rb.report("threshold_dependence"))[0][4]
    _, missing, post, _ = aa.posteriors(args, cell, sources)
    D = aa.design(x, g)
    ratio = np.ones_like(base)
    m = missing[:n]
    for j, (key, f) in enumerate(zip(panels, folds, strict=True)):
        for k in np.unique(f):
            t, q = np.flatnonzero(f != k), np.flatnonzero(m & (f == k))
            if len(q):
                ratio[j, q] = adjust(*D, post[0], g, y, t, q)
        a = ref[j]
        v = a * ratio[j] / (1 - a + a * ratio[j])
        row = missing_eval["order"]["full"]
        score = ps.po.paired(y, slice(None), a, v)
        cv.equal([score["fixed"], score["harmed"]], [row["fixed"][j], row["harmed"][j]])
        assert abs(score["log_gain"] - row["by_split_log_gain"][j]) < 6e-5
    variants = audit.refit(args, cell, panels, folds, base, sources, old)[1:]
    bank = combine(base, variants, m, ratio)
    near = nr.neighbors(x, g, cell, n)
    w, drop, _ = nr.weights(folds, g, near, n)
    local = []
    other = []
    for model in bank:
        pay, check, outside, err, truth, digest = tp.pp.verify(ids, g, cell, folds, near, w[:, 0], model)
        cv.equal(truth, y)
        local.append(check)
        other.append(np.where(pay, outside, model[0]))
    sources["official_training"] = digest

    def pool(weight):
        return np.where(pay, np.einsum("ijk,kj->ik", bank, weight), bank[:, 0])

    local = np.stack(local)
    other = np.stack(other)
    np.testing.assert_allclose(local, pool(w[:, 0]), atol=1e-11, rtol=0)
    cv.equal(local >= 0.5, pool(w[:, 0]) >= 0.5)
    for j, report in enumerate(
        (
            old["pooled"]["perfect"]["peers"],
            old["pooled"]["perfect"]["paid"],
            missing_eval["pooled"]["perfect"]["full"],
        )
    ):
        assert ps.po.paired(y, slice(None), local[0], local[j + 1]) == report
    uniform = pool(w[:, 4])
    omitted = np.stack([pool(drop[:, j]) for j in range(len(panels))] + [other])
    intervals, _ = cv.up.sleep_propensity.assess(y, g[:n], [(local[0], local[4:])], NAMES)
    parts = [(base[j], bank[4:, j]) for j in range(len(panels))]
    panel_stats = ps.evaluate(args, folds, panels, parts, NAMES)
    summary = {}
    bad = ((ref >= 0.5) != y).sum(0)

    def pair(a, i, ix=slice(None)):
        return ps.po.paired(y, ix, a[0], a[i + 4])

    for i, key in enumerate(NAMES):
        record = pair(local, i)
        u = pair(uniform, i)
        present = pair(local, i, ~m)
        absent = pair(local, i, m)
        for metric in ("after", "fixed", "harmed", "net"):
            cv.equal(present[metric] + absent[metric], record[metric])
        change = [pair(a, i)["net"] for a in omitted]
        common = pair(local, i, bad == 9)["fixed"]
        harm = pair(local, i, bad == 0)["harmed"]
        single = [pair(a, i) for a in bank.transpose(1, 0, 2)]
        positive = all(min(row["net"], row["log_gain"]) > 0 for row in single)
        good = positive and intervals[key]["net"][1] > 0 and min(change) > 0 and common > harm
        summary[key] = dict(
            verified=record,
            uniform=u,
            known_or_inactive=present,
            missing=absent,
            ci=intervals[key],
            shared_repairs=common,
            shared_harms=harm,
            omission_net=change,
            supported=bool(good),
            remaining=int(np.ceil(0.98 * n) - record["after"]),
        )
        print(key, record, change, common, harm, flush=True)
    report = dict(
        protocol=PROTOCOL,
        sources=sources,
        omitted=[*panels, "new_sixfold_twelvefold"],
        methods=summary,
        weight_error=err,
        panels=panel_stats,
        order=NAMES,
        formal=formal(args, z, cell, D, post[0], missing, sources),
        limits="Adaptive analysis. Full roster diagnostic uses one refit per branch. Pool uses separate group-excluded development fits. No test scores or labels.",
    )
    (cv.REPORT / "joined_ages.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
