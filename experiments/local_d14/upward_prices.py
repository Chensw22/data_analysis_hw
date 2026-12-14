"""Re-evaluate the frozen upward price decision on three further training partitions."""

import json
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.local_d14 import (
    aligned_regional as ar,
    booking3,
    extra_transfer as extra,
    late_stable,
    late_transfer,
    pooled_states,
    sleep_propensity,
)
from experiments.local_d14.roster_contrasts import CACHE, REPORT, profiles

PANELS = ar.PANELS + ar.ADDITIONAL
ARMS = ("up", "raw_regional", "regional_only", "pooled_only")
equal = np.testing.assert_array_equal


def changes(base, root, raw, paid, food, reg, score):
    assert np.isfinite(reg[:, np.isfinite(score)]).all()
    # All the original and adjusted classifications must agree on the negative label.
    active = (np.array([base, root, raw[0], raw[1], paid, food]) < 0.5).all(0) & np.isfinite(score)

    def vote(*probs):
        yes = active & (np.array(probs) >= 0.6).all(0)
        return np.where(yes, np.mean(probs, axis=0), base)

    return np.stack([vote(reg[1], score), vote(reg[0], score), vote(reg[1]), vote(score)])


def source(key, x, y, g, ids):
    n = len(y)
    fold, raw, stages, refs = extra.source(key, x, y, g, ids)
    refits = extra.refits(None, key, x, y, g, ids, fold, raw)
    root = refs["official" if key == "test" else "ranked"]
    base, _ = extra.decisions(fold, stages, refits, root)
    paid = root
    if key == "test":
        names, best = late_stable.scored()
        equal(names, ids[n:])
        equal(best >= 0.5, base >= 0.5)
        assert ((best >= 0.5) != (root >= 0.5)).sum() == 24
        base = best
        with np.load(CACHE / "aligned.npz") as z:
            equal(z["ids"], ids)
            paid = z["paid"][n:]
    return fold, (base, root, raw, paid, stages[-1])


def test(x, y, g, ids, digest, rows, arrays):
    n = len(y)
    _, inputs = source("test", x, y, g, ids)
    with np.load(ar.OUT / "test.npz") as z:
        for k, v in dict(ids=ids, labels=y, digest=digest, checkpoint=booking3.WEIGHT, seed=441).items():
            equal(z[k], v)
        reg = z["scores"]
    a, h = np.where(rows < n)[0], np.where(rows >= n)[0]
    assert not np.intersect1d(g[:n], g[n:]).size
    score = np.full(len(ids) - n, np.nan)
    score[rows[h] - n] = pooled_states.fit(arrays, a, h, y[rows[a]], "joint")[0]
    out = changes(*inputs, reg, score)
    diff = (out >= 0.5) != (inputs[0] >= 0.5)
    picks = np.flatnonzero(diff[0])
    assert len(picks) == 13 and not (inputs[0][picks] >= 0.5).any()
    check = np.searchsorted(rows, picks + n)
    equal(rows[check], picks + n)
    summary = dict(
        ids=ids[n + picks].tolist(),
        changes=diff.sum(1).tolist(),
        score=score[picks].round(6).tolist(),
        regional=reg[1, picks].round(6).tolist(),
        food=inputs[-1][picks].round(6).tolist(),
    )
    return check, summary, inputs[0], local(inputs, reg, score)


def selected(mask, y):
    return dict(fixed=int((mask & (y == 1)).sum()), harmed=int((mask & (y == 0)).sum()))


def local(inputs, reg, score):
    _, _, raw, paid, food = inputs
    # Apply exactly the same rule on either side of the official split.
    controls = changes(food, paid, raw, paid, food, reg, score)
    return food, controls[:1]


def local_report(ids, g, y, parts, official, best):
    prior = json.loads((REPORT / "upward_prices.json").read_text())
    gain, _ = sleep_propensity.assess(y, g, parts, ("up",))
    delta = gain["up"]
    for k in ("net", "fixed", "harmed"):
        assert delta[k] == prior["metrics"]["all"]["up"][k]
    n = len(y)
    ref, out = official[0], official[1][0]
    with np.load(CACHE / "food_density.npz") as z:
        equal(ids, z["ids"])
        equal(g, z["group"])
        np.testing.assert_allclose(ref, z["chosen"][n:], atol=1e-12, rtol=0)
    flip = (ref >= 0.5) != (out >= 0.5)
    assert not (ref[flip] >= 0.5).any()
    before = [int(((p >= 0.5) == y).sum()) for p, _ in parts]
    after = [int(((p[0] >= 0.5) == y).sum()) for _, p in parts]
    parts_np = {key: np.r_[a[0], out] for key, (_, a) in zip(PANELS, parts, strict=True)}
    dest = CACHE / "upward_prices.npz"
    np.savez_compressed(dest, ids=ids, group=g, **parts_np)
    with np.load(dest) as z:
        for key, v in parts_np.items():
            equal(z[key], v)
    extracted = ids[n:][flip & (best < 0.5)]
    equal(extracted, prior["test"]["ids"])
    d = dict(
        protocol="eacde293",
        panels=PANELS,
        train=n,
        correct_before=before,
        correct_after=after,
        accuracy_pct=np.round(100 * np.array(after) / n, 5).tolist(),
        order=["mean", "lower", "upper"],
        increment=delta,
        test=dict(
            rows=len(ref),
            local_up=int(flip.sum()),
            already_positive=int((flip & (best >= 0.5)).sum()),
            old_disagreement=int(((ref >= 0.5) != (best >= 0.5)).sum()),
            new_disagreement=int(((out >= 0.5) != (best >= 0.5)).sum()),
        ),
        cache=dest.name,
        sha256=ar.sha256(dest),
        limits="Adaptive development. Every validation order is held out of its label fits. The changes are relative to food_density.",
    )
    print(d)
    (REPORT / "upward_local.json").write_text(json.dumps(d, indent=2) + "\n")


def run(full_local=False):
    x, y, g, ids = booking3.load_manifest()
    n = len(y)
    cell = profiles(x, g)[0]
    digest = ar.tables(x, g)[1]
    rows, arrays = pooled_states.design(x, g)
    i = rows[rows < n]
    check, summary, best, official = test(x, y, g, ids, digest, rows, arrays)
    previous = json.loads((REPORT / "opposed_prices.json").read_text())
    pooled = json.loads((REPORT / "pooled_states.json").read_text())
    parts = []
    stability = []
    peak = 0
    for key in PANELS:
        fold, inputs = source(key, x, y, g, ids)
        reg = np.full((2, n), np.nan)
        score = np.full(n, np.nan)
        for k in np.unique(fold):
            spec = ar.specs(key, int(k), y, g, ids, cell, digest)
            equal(spec["t"], np.flatnonzero((fold != k) & (cell[:n] < 4)))
            equal(spec["q"], np.flatnonzero((fold == k) & (cell[:n] < 4)))
            with np.load(ar.OUT / f"{key}{k}.npz") as z:
                for name, v in spec.items():
                    equal(z[name], v)
                reg[:, spec["q"]] = z["scores"]
                if key in ar.ADDITIONAL:
                    peak = max(peak, int(z["peak"]))
            t, h = np.where(fold[i] != k)[0], np.where(fold[i] == k)[0]
            assert not np.intersect1d(g[i[t]], g[rows[np.r_[h, check]]]).size
            v, _ = pooled_states.fit(arrays, t, np.r_[h, check], y[i[t]], "joint")
            score[i[h]] = v[: len(h)]
            stability.append(v[len(h) :])
        assert int(((score[i] >= 0.5) == y[i]).sum()) == pooled["correct"][late_transfer.PANELS.index(key)][0]
        parts.append(local(inputs, reg, score) if full_local else (inputs[0], changes(*inputs, reg, score)))
    if full_local:
        return local_report(ids, g, y, parts, official, best)
    results = {}
    for name, part in zip(("first", "additional", "all"), (parts[:3], parts[3:], parts), strict=True):
        print(name, flush=True)
        results[name], ok = sleep_propensity.assess(y, g, part, ARMS)
        if name == "additional":
            primary = results[name]["up"]
            net = np.subtract(primary["fixed"], primary["harmed"])
            advance = bool(ok and (net > 0).all() and min(primary["by_split_log_gain"]) > 0)
    assert results["first"]["up"] == previous["results"]["up"]
    yes = np.stack([(a[0] >= 0.5) != (b >= 0.5) for b, a in parts])
    count = yes.sum(0)
    stats = dict(
        all=selected(count >= 1, y),
        once=selected(count == 1, y),
        repeated=selected(count >= 2, y),
        new_to_additional=selected((count > 0) & ~yes[:3].any(0), y),
        by_count=[selected(count == k, y) for k in range(1, 7)],
    )
    T = np.array(stability)
    assert T.shape == (20, len(check))
    summary["refits_50"] = (T >= 0.5).sum(0).tolist()
    summary["refits_60"] = (T >= 0.6).sum(0).tolist()
    print(net, advance, stats, summary["refits_50"], summary["refits_60"])
    d = dict(
        protocol="7fb26723",
        panels=PANELS,
        order=["mean", "lower", "upper"],
        metrics=results,
        by_passenger=stats,
        test=summary,
        peak_mib=peak,
        advance=advance,
        limits="Post-hoc direction selected on development data. Different folds reuse outcomes. Local reference is a proxy for the historical ensemble.",
    )
    (REPORT / "upward_prices.json").write_text(json.dumps(d, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    with threadpool_limits(1):
        run("--local" in sys.argv)
