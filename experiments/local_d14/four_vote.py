"""Assess same-fold four-way agreement with both possible historical votes."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import deck_upward as u
from experiments.local_d14.deck_upward import up, same_vote, CACHE, REPORT, profiles, sha256

NAMES = ("all", "new_only", "old_only")


def rules(base, raw, paid, food, pair, joint, pooled):
    p, root = base
    initial = np.max(np.stack([p, root, *raw[:2], paid, food]), axis=0) < 0.5
    a, b = pair
    earlier = (a >= 0.6) & (pooled >= 0.6)
    later = (b >= 0.6) & (joint >= 0.6)
    use = [earlier & later, later & ~earlier, earlier & ~later]
    both = (joint + b) * 0.5
    old = (pooled + a) * 0.5
    return np.where(initial & np.stack(use), np.stack([0.5 * (both + old), both, old]), p)


def labels(source, i, offset=0):
    base, root, raw, paid, food = source
    r = i - offset
    return (base[r], root[r]), np.stack(raw)[:, r], paid[r], food[r]


def panels(x, y, g, ids, predict, reg, valid):
    prev = json.loads((REPORT / "deck_upward.json").read_text())["development"]
    i = np.flatnonzero(valid[: len(y)])
    parts = []
    for index, key in enumerate(up.PANELS):
        fold, data = up.source(key, x, y, g, ids)
        scores = np.full((2, len(y)), np.nan)
        for k in np.unique(fold):
            t, q = np.where(fold != k)[0], np.where(fold == k)[0]
            j, a, b = predict(t, q, True)
            scores[:, j] = np.stack([a, b])
        assert np.isfinite(scores[:, i]).all()
        inputs = labels(data, i)
        p = inputs[0][0]
        out = rules(*inputs, reg[key][:, i], *scores[:, i])
        parts.append((p, out))
        for j, name in enumerate(("both", "old")):
            selected = ((out[0] >= 0.5) | (out[j + 1] >= 0.5)) & (p < 0.5)
            for r, v in up.selected(selected, y[i]).items():
                assert v == prev["metrics"][name][r][index]
    score = up.sleep_propensity.assess
    report, good = score(y[i], g[i], parts, NAMES)
    group = np.floor(np.log(x.TotalPaid.to_numpy()[i]) / np.log(1.02)).astype(int)
    bands, _ = score(y[i], group, [(v, w[:1]) for v, w in parts], NAMES[:1])
    counts = np.stack([(w[0] >= 0.5) & (p < 0.5) for p, w in parts]).sum(0)
    by_count = [up.selected(counts == j, y[i]) for j in range(1, 7)]
    unique = up.selected(counts > 0, y[i])
    print("unique", unique, by_count, flush=True)
    return dict(
        metrics=report,
        price=bands,
        unique=unique,
        by_count=by_count,
        passed=bool(good and bands["all"]["net"][1] > 0),
    )


def sensitivity(eta, raw, stages, inner, pair, joint, pooled, cell, j):
    runs = []
    blend = (raw[0] + raw[1]) / 2
    paid = np.where(cell < 2, (blend + raw[2]) / 2, blend)
    for value in (False, True):
        parent = same_vote.reference(eta, value)
        best = up.extra.decisions(np.zeros(len(eta), int), stages, inner, parent)[0]
        out = rules((best[j], parent[j]), raw[:, j], paid[j], stages[-1, j], pair, joint, pooled)
        runs.append((best[j] < 0.5) & (out[0] >= 0.5))
    return np.stack(runs)


def history_parts(x, y, g, ids, predict, valid, measure):
    meta, _, cell, jobs = u.signature(x, y, g, ids)
    changes = []
    people = []
    with np.load(u.PATH) as new, np.load(u.PLAIN) as old:
        for key, value in meta.items():
            up.equal(new[key], value)
            up.equal(old[key], value)
        assert int(old["cols"]) == 19
        peak = int(old["peak"])
        for k, (_, candidates) in enumerate(jobs):
            tag = f"fold{k}"
            t, q = same_vote.get_rows(tag)
            mask = np.full(len(y), -1)
            mask[t] = y[t]
            eta, raw, _ = same_vote.layers(tag, ids, mask, t, q)
            i, s, b = predict(t, q, True)
            j = np.flatnonzero(valid[q])
            up.equal(q[j], i)
            selected = valid[candidates]
            up.equal(candidates[selected], i)
            pair = np.stack([z[f"p{k}"][selected] for z in (old, new)])
            with np.load(CACHE / f"same_vote_{tag}.npz") as record:
                for key, val in dict(t=t, q=q, ids=ids[q], labels=y[t], raw=raw).items():
                    up.equal(record[key], val)
                runs = measure(eta, raw, record["stages"], record["inner"], pair, s, b, cell[q], j)
            changes.append(runs)
            people.append(i)
    i = np.concatenate(people)
    assert len(i) == 3191 and len(np.unique(i)) == len(i)
    return changes, people, peak


def history(x, y, g, ids, predict, valid):
    changes, people, peak = history_parts(x, y, g, ids, predict, valid, sensitivity)
    i = np.concatenate(people)
    choice = np.hstack(changes)

    def bound(z, target):
        gains = z * (2 * target.astype(int) - 1)
        return [int(gains.min(0).sum()), int(gains.max(0).sum())]

    res = bound(choice, y[i])
    print("history", res, up.selected(choice.all(0), y[i]), flush=True)
    return dict(
        n=len(i),
        bounds=res,
        fold_bounds=[bound(m, y[j]) for m, j in zip(changes, people, strict=True)],
        invariant=up.selected(choice.all(0), y[i]),
        possible=up.selected(choice.any(0), y[i]),
        peak_mib=peak,
        cache=sha256(u.PLAIN),
    )


def test(x, y, g, ids, predict, reg, valid):
    n = len(y)
    f, data = up.source("test", x, y, g, ids)
    t, q = same_vote.get_rows("full")
    i, s, b = predict(t, q, True)
    up.equal(i, q[valid[q]])
    pair = reg["test"][:, i]
    args = labels(data, i, n)
    out = rules(*args, pair, s, b)
    actual = (out[0] >= 0.5) & (args[0][0] < 0.5)
    previous = [
        json.loads((REPORT / (name + ".json")).read_text())["test"]["ids"]
        for name in ("deck_upward", "upward_prices")
    ]
    up.equal(np.intersect1d(*previous), ids[i[actual]])
    eta, raw, _ = same_vote.layers("full", ids, y, t, q)
    fold, stored, stages, _ = up.extra.source("test", x, y, g, ids)
    up.equal(f, fold)
    np.testing.assert_allclose(raw, stored, atol=1.0e-10, rtol=0)
    inner = up.extra.refits(None, "test", x, y, g, ids, f, stored)
    flags = sensitivity(eta, raw, stages, inner, pair, s, b, profiles(x, g)[0][q], i - n)
    historical = same_vote.binary_vote.official_vote(ids[q])[i - n]
    rebuilt = np.where(historical, flags[1], flags[0])
    info = dict(
        ids=ids[i[actual]].tolist(),
        count=int(actual.sum()),
        invariant=int(flags.all(0).sum()),
        possible=int(flags.any(0).sum()),
        replayed=int(rebuilt.sum()),
        difference=int((actual != rebuilt).sum()),
        robust_and_selected=int((actual & flags.all(0)).sum()),
    )
    print(info, flush=True)
    return info


def run():
    x, y, g, ids = up.booking3.load_manifest()
    predict, reg, valid, _ = u.setup(x, y, g, ids)
    dev = panels(x, y, g, ids, predict, reg, valid)
    matched = history(x, y, g, ids, predict, valid)
    actual = test(x, y, g, ids, predict, reg, valid)
    result = dict(
        protocol="4f32ddbb",
        panels=up.PANELS,
        arms=NAMES,
        order=["mean", "lower", "upper"],
        development=dev,
        matched=matched,
        test=actual,
        advance=dev["passed"] and matched["bounds"][0] > 0,
        limits="Chosen after inspecting earlier agreements on overlapping development labels. Bounds apply only to the historical binary vote with fixed continuous term, excluding later interventions.",
    )
    (REPORT / "four_vote.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
