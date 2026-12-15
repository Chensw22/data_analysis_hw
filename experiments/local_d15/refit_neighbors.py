"""Fit the two neighborhood calibrators without inheriting the old cross-partition ballot."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.support_d13 import run as support
from experiments.local_d15 import historical_gap as gap, matched_down as md
from experiments.local_d15.keep_vote import rv, fr, sv, et, ROOT, equal, MAIN, late_transfer

PROTOCOL = "81ecf570"
ARMS = ("baseline", "both", "zero", "earth")
SPECS = (("zero", ("spatial", "demographic"), 24, 0), ("earth", ("tab", "joint", "risk"), 80, 2))


def features(tag, ids, y, g, data, t, q):
    equal(support.get_rows(tag)[0], t)
    assert not np.intersect1d(g[t], g[q]).size
    labels = np.full(len(y), -1, dtype=int)
    labels[t] = y[t]
    rows, z, fields = support.features(tag, ids, labels, data)
    equal(rows, q)
    assert np.isfinite(z).all()
    return [
        (z[:, cols], np.asarray(fields)[cols])
        for _, use, _, _ in SPECS
        for cols in [[j for j, k in enumerate(fields) if k.split("_")[0] in use]]
    ]


def simulate(ids, y, t, q, cell, eta, raw, tab, data, k):
    if k is None:
        frame = pd.read_csv(
            ROOT / "artifacts/proposal_online_first_counts15/test_probabilities.csv",
            converters={"probability": float},
        )
        equal(frame.PassengerId, ids[q])
        m = frame.probability.to_numpy()
        equal(m >= 0.5, rv.ma.original(ids[q]))
    else:
        m = rv.ma.mf.forecasts(k, ids, t, q, y[t])
    scores, values = rv.refit(data, y, t, q)
    if k is None:
        rv.verify(ids[q], scores, values)
    vote = rv.ballots(cell[q] == 4, m, tab, raw, scores, values)[MAIN]
    return sv.reference(eta, vote)


def predict(prior, delta, stages, inner):
    zero, earth = delta
    increments = np.stack([np.zeros_like(zero), zero + earth, zero, earth])
    p = expit(logit(prior) + increments)
    p[0] = prior
    f = np.zeros(len(prior), int)
    return np.stack([et.decisions(f, stages, inner, b)[0] >= 0.5 for b in p])


def history(args, cell, gate, data, raw):
    x, y, g, ids = args
    rows = []
    banks = [[], []]
    for k, (t, q, eta, stages, inner, shift, votes) in enumerate(rv.ve.held_inputs(x, y, g, ids, cell)):
        p = simulate(ids, y, t, q, cell, eta, votes[3], votes[2], data, k)
        views = features(f"fold{k}", ids, y, g, raw, t, q)
        delta = np.full((2, len(q)), np.nan)
        for j, ((_, _, pen, w), (z, _)) in enumerate(zip(SPECS, views, strict=True)):
            banks[j].append((q, z, p))
            for fold in range(4):
                b = ids[q].astype("U4").astype(int) % 4 == fold
                a = ~b
                assert not np.intersect1d(g[q[a]], g[q[b]]).size
                beta = support.fit(z[a], p[a], y[q[a]], pen * len(q) / 1800, w)
                delta[j, b] = (z[b] @ beta) * gate[j, q[b]]
        assert np.isfinite(delta).all()
        before = predict(p, delta, stages, inner)
        # Separate implementation of the late rank and support conditions.
        check = md.kv.independent(logit(p) + delta.sum(0) - np.log(2.0), p, stages, inner, True)[0]
        equal(check, before[1])
        with np.load(sv.CACHE / f"same_vote_fold{k}.npz") as z:
            equal(z["q"], q)
            base = z["raw"][:2].mean(0) >= 0.5
        final = expit(logit(stages[-1]) + shift) >= 0.5
        a = cell[q] == 4
        rows.append((q[a], np.full(a.sum(), k), before[:, a], (base & ~final)[a]))
        print("fold", k, len(q), flush=True)
    idx, f, prior, down = [np.concatenate(r, axis=-1) for r in zip(*rows, strict=True)]
    assert len(np.unique(idx)) == len(idx) == 1637
    return (idx, f, prior, down), banks


def full(args, cell, gate, data, raw, banks):
    x, y, g, ids = args
    t, q = sv.get_rows("full")
    equal(t, np.arange(len(y)))
    equal(q, np.arange(len(y), len(ids)))
    eta, base, tab = sv.layers("full", ids, y, t, q)
    inner = et.refits(None, "test", x, y, g, ids, np.zeros(len(q), int), base)
    p = simulate(ids, y, t, q, cell, eta, base[0], tab, data, None)
    views = features("full", ids, y, g, raw, t, q)
    summary = {}
    delta = []
    hashes = json.loads((ROOT / "reports/proposal_d13_neighborhood/selection.json").read_text())["sources"]
    for j, ((name, _, pen, w), (z, fields)) in enumerate(zip(SPECS, views, strict=True)):
        path = ROOT / "experiments/support_d13" / (name + ".npz")
        assert fr.cv.b.sha256(path) == hashes[str(path.relative_to(ROOT))]
        with np.load(path) as saved:
            for key, v in dict(ids=ids[q], fields=fields, gate=gate[j, q]).items():
                equal(saved[key], v)
            np.testing.assert_allclose(z, saved["x"], rtol=0, atol=1e-10)
            archived = (saved["x"] @ saved["beta"]) * saved["gate"]
        r, X, prior = [np.concatenate(r) for r in zip(*banks[j], strict=True)]
        assert len(r) == len(np.unique(r)) == 8532 and not np.intersect1d(g[r], g[q]).size
        beta = support.fit(X, prior, y[r], pen * len(r) / 1350, w)
        v = (z @ beta) * gate[j, q]
        delta.append(v)
        a = cell[q] == 4
        summary[name] = dict(
            eligible=int(gate[j, q][a].sum()),
            correlation=float(np.corrcoef(v[a], archived[a])[0, 1]),
            rms=float(np.mean((v[a] - archived[a]) ** 2) ** 0.5),
            width=int(len(beta)),
        )
    order, reference = fr.four_choice.scored()
    equal(ids[q], order)
    real = reference >= 0.5
    protected = real != (late_transfer.official(order) >= 0.5)
    equal(protected.sum(), 34)
    assert fr.cv.b.sha256(fr.CACHE) == json.loads((fr.cv.REPORT / "full_roster.json").read_text())["sha256"]
    with np.load(fr.CACHE) as z:
        equal(z["ids"], order)
        stages = np.stack([z[k] for k in et.STAGES])
        prior = predict(p, delta, stages, inner)
        check = md.kv.independent(logit(p) + delta[0] + delta[1] - np.log(2.0), p, stages, inner, True)[0]
        equal(check, prior[1])
        down = (cell[q] == 4) & (z["ranked"] >= 0.5) & (z["combined"] < 0.5) & ~protected
    return (prior, real, down), summary


def assess(args, cell, held, test):
    x, y, g, ids = args
    n = len(y)
    age = x.Age.to_numpy(float)
    truth = y == 1
    idx, f, prior, down = held
    proxy, real, target = test
    missing = cell[:n] == 4
    missing[idx] = False
    equal([missing.sum(), target.sum()], [140, 109])
    potential, _ = gap.recover(x, y, g, ids, missing)
    loss = truth & potential
    equal([potential.sum(), loss.sum()], [38, 10])
    report = {}
    for name, base, p in zip(ARMS, prior, proxy, strict=True):
        selected, other = np.zeros((2, n), bool)
        selected[idx] = down & base
        other[idx] = down & ~base
        train = [selected & ~truth, selected & truth, other, other & truth, loss, missing & truth]
        flags = [target & p & real, target & p & ~real, target & ~p & real, target & ~p & ~real]
        equal(np.sum(flags, 0), target)
        by_fold = np.bincount(f, weights=(selected * (1 - 2 * y))[idx]).astype(int)
        rng = np.random.default_rng(md.SEED)
        a = md.totals(g[:n], age[:n], train, rng)
        b = md.totals(g[n:], age[n:], flags, rng)
        pooled = md.stress(a.sum(1, keepdims=True), b.sum(1, keepdims=True))
        stratified = md.stress(a, b)
        mismatch = int(((p != real) & (cell[n:] == 4)).sum())
        counts = b[0].sum(0)
        iou = float(counts[0] / counts[:3].sum())
        advance = bool(
            mismatch < 44
            and iou > 75 / 90
            and by_fold.min() >= 0
            and min(pooled["matched"][1], stratified["matched"][1]) > 0
        )
        if name == "baseline":
            saved = json.loads((fr.cv.REPORT / "historical_gap.json").read_text())
            equal(mismatch, 44)
            equal(by_fold, saved["historical_by_fold"])
            equal(a[0], saved["train"])
            equal(b[0], saved["test"])
            assert pooled == saved["pooled"] and stratified == saved["stratified"]
        report[name] = dict(
            different=mismatch,
            iou=iou,
            selection_change=int(((p != proxy[0]) & target & real).sum()),
            eligibility_change=int(((p != proxy[0]) & target).sum()),
            training=a[0].tolist(),
            test=b[0].tolist(),
            fold=by_fold.tolist(),
            pooled=pooled,
            stratified=stratified,
            advance=advance,
        )
        print(
            name,
            mismatch,
            counts,
            report[name]["selection_change"],
            report[name]["eligibility_change"],
            by_fold,
            pooled["matched"],
            stratified["matched"],
            advance,
            flush=True,
        )
    return report


def run():
    args = fr.cv.b.load_manifest()
    x, y, g, ids = args
    cell = fr.cv.at.profiles(x, g)[0]
    data = rv.designs(ids)
    raw = support.raw(ids)
    gate = np.stack(
        [x[support.FEES].sum(axis=1).to_numpy() == 0, x.HomePlanet.eq("Earth").fillna(False).to_numpy(bool)]
    )
    held, banks = history(args, cell, gate, data, raw)
    test, info = full(args, cell, gate, data, raw, banks)
    results = assess(args, cell, held, test)
    report = dict(
        protocol=PROTOCOL,
        seed=md.SEED,
        draws=md.DRAWS,
        train_columns=md.TRAIN,
        test_columns=md.TEST,
        prior="59376537 continuous part and fold-specific v96 plus two receipt rules on unpaid Earth",
        alignment=info,
        results=results,
        advance=results["both"]["advance"],
        limits="Development analysis only. The two original readout offsets cannot be observed on every held row and are replaced by a consistent proxy. Both disagreement transfer and worst-case losses in the 140 missing rows remain assumptions.",
    )
    (fr.cv.REPORT / "refit_neighbors.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
