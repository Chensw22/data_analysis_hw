"""Separate dropping an old hard vote from replacing the probability estimator."""

import json
from itertools import permutations

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from experiments.local_d15 import mitra_agreement as ma
from experiments.local_d15.vote_substitution import et, sv, fr, held_inputs, equal

ARMS = ("old_vote_late", "old_late", "new_vote_late", "new_late", "old_vote", "old", "new_vote", "new")
COMPARISONS = (
    "remove_vote_first",
    "remove_vote_last",
    "model_first",
    "model_last",
    "remove_late_first",
    "remove_late_last",
    "vote_contribution",
    "model_contribution",
    "late_contribution",
    "total",
    "both_support",
    "only_new_support",
)


def replay(eta, stages, inner, shift, active, vote):
    p = np.where(shift == 0, stages[-1], expit(logit(stages[-1]) + shift))
    f = np.zeros(len(eta), int)
    inputs = (sv.reference(eta, vote), expit(eta), sv.reference(logit(p), vote), p)
    values = np.stack([et.decisions(f, stages, inner, a)[0] for a in inputs])
    values = np.vstack((values, inputs))
    equal(values[-1, active], p[active])
    return values


def panels(x, y, g, ids, cell):
    rows = []
    for k, (t, q, eta, stages, inner, shift, _) in enumerate(held_inputs(x, y, g, ids, cell)):
        vote = ma.mf.forecasts(k, ids, t, q, y[t]) >= 0.5
        values = replay(eta, stages, inner, shift, cell[q] == 4, vote)
        rows.append((q, np.full(len(q), k), values))
    idx, fold, values = (np.concatenate(a, axis=-1) for a in zip(*rows, strict=True))
    assert len(idx) == len(np.unique(idx)) == 8532
    return idx, fold, values


def test(x, y, g, ids, cell):
    t, q = sv.get_rows("full")
    equal(t, np.arange(len(y)))
    equal(q, np.arange(len(y), len(ids)))
    target = cell[q] == 4
    eta, raw, _ = sv.layers("full", ids, y, t, q)
    inner = et.refits(None, "test", x, y, g, ids, np.zeros(len(q), int), raw)
    vote = ma.original(ids[q])
    assert fr.cv.b.sha256(fr.CACHE) == json.loads((fr.cv.REPORT / "full_roster.json").read_text())["sha256"]
    with np.load(fr.CACHE) as z:
        equal(ids[q], z["ids"])
        stages = np.stack([z[k] for k in et.STAGES])
        values = replay(eta, stages, inner, z["shift"], target, vote)
        np.testing.assert_allclose(z["combined"][target], values[-1, target], rtol=0, atol=1e-12)
    names, p = fr.four_choice.scored()
    equal(names, ids[q])
    return q, values, p >= 0.5


def changes(p):
    a, b, c, d, e, f, h, j = p >= 0.5
    return np.stack(
        [a != b, h != j, a != c, f != j, a != e, d != j, a != j, (a != j) & (b == j), (a != j) & (b != j)]
    )


def effects(right):
    values = right.astype(float)
    a, b, c, d, e, f, h, j = values
    parts = np.zeros((3, len(a)))
    for order in permutations(range(3)):
        k = 0
        for factor in order:
            step = k + (1 << factor)
            parts[factor] += values[step] - values[k]
            k = step
    equal(parts.sum(0), 6 * (j - a))
    return np.stack(
        [b - a, j - h, c - a, j - f, e - a, j - d, *parts / 6, j - a, (j - a) * (b == j), (j - a) * (b != j)]
    )


def bootstrap(group, delta):
    _, i = np.unique(group, return_inverse=True)
    mat = np.array([np.bincount(i, weights=d) for d in delta]).T
    values, n = np.unique(mat, return_counts=True, axis=0)
    draws = np.random.default_rng(20261215).multinomial(len(mat), n / len(mat), 10000) @ values
    return np.quantile(draws, [0.025, 0.975], axis=0).T.round(3)


def evaluate(y, group, fold, p, target):
    correct = (p >= 0.5) == y
    delta = effects(correct) * target
    ci = bootstrap(group, delta)
    result = {}
    for k, d, interval in zip(COMPARISONS, delta, ci, strict=True):
        gain = d.sum()
        row = result[k] = dict(
            net=round(float(gain), 6),
            interval=interval.tolist(),
            by_fold=np.bincount(fold, weights=d).round(6).tolist(),
        )
        if k not in COMPARISONS[6:9]:
            row.update(fixed=int((d > 0).sum()), harmed=int((d < 0).sum()))
    return dict(rows=int(target.sum()), correct=correct[:, target].sum(1).tolist(), changes=result)


def inspect_test(p, actual, target, groups):
    a, b, c, d = p[[0, 1, 6, 7]] >= 0.5
    send = (d != actual) & target
    result = {}
    for k, m in zip(COMPARISONS[:6] + COMPARISONS[9:], changes(p), strict=True):
        s = m & target
        result[k] = dict(
            affected=int(s.sum()), in_111=int((s & send & (a != d)).sum()), in_141=int((s & send).sum())
        )
    overlap = send & (a != d)
    equal([send.sum(), overlap.sum()], [141, 111])
    return dict(
        rows=int(target.sum()),
        different_from_incumbent=(((p >= 0.5) != actual) & target).sum(1).tolist(),
        votes=result,
        routes=[
            dict(
                old_support=bool(i),
                new_with_vote_support=bool(j),
                count=int((overlap & ((b == d) == i) & ((c == d) == j)).sum()),
            )
            for i in [0, 1]
            for j in [0, 1]
        ],
        orders=len(np.unique(groups[overlap])),
        up=int((overlap & d).sum()),
    )


def run():
    args = fr.cv.b.load_manifest()
    x, y, g, ids = args
    assert "Transported" not in x
    cell = fr.cv.at.profiles(x, g)[0]
    idx, fold, dev = panels(*args, cell)
    target = cell[idx] == 4
    sub = target & ((dev[0] >= 0.5) != (dev[-1] >= 0.5))
    equal([target.sum(), sub.sum()], [1637, 260])
    q, full, official = test(*args, cell)
    report = dict(
        protocol="506c90fd",
        initial="7895dbad",
        models=ARMS,
        bootstrap=10000,
        all=evaluate(y[idx], g[idx], fold, dev, target),
        disagreements=evaluate(y[idx], g[idx], fold, dev, sub),
        test=inspect_test(full, official, cell[q] == 4, g[q]),
        limits="Reused development orders. Group bootstrap is conditional on fitted predictions. V96 is only a historical substitute. Test comparisons measure decision overlap and use no outcomes. Attributions average all six orders of operations.",
    )
    prev = json.loads((fr.cv.REPORT / "mitra_agreement.json").read_text())["results"]["mitra_only"]
    for key in ("all", "disagreements"):
        r = report[key]["changes"]
        for field in ("net", "by_fold", "fixed", "harmed"):
            equal(r["total"][field], prev[field])
            np.testing.assert_array_equal(
                np.add(r["both_support"][field], r["only_new_support"][field]), prev[field]
            )
        print(key, report[key]["correct"], [(k, v["net"], v["interval"]) for k, v in r.items()])
    print(report["test"])
    (fr.cv.REPORT / "vote_effects.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
