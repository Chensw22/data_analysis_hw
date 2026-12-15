"""Average cabin radius choices using training-order weights, with all other stages fixed."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15.full_roster import cv, sc, ss, tw, CACHE, rn, booking3_eval

NAMES = ("average", "frequency", "increment", "remove")
N = 256
SEED = 20270216


def estimate(pairs, t, q, order, labels, p, rng):
    assert p.shape == labels.shape == t.shape and not np.intersect1d(order[t], order[q]).size
    _, ix = np.unique(order[t], return_inverse=True)
    m = ix.max() + 1
    weights = rng.exponential(size=(N, m))
    weights *= m / weights.sum(1, keepdims=True)
    weights = weights[:, ix]
    d = labels - p
    h = p * (1 - p)
    offset, choices = rn.offsets(pairs, t, q, labels, p)
    shifts = np.repeat(offset[:1], len(NAMES), axis=0)
    selected = []
    for r, ((old, new), penalty) in enumerate(zip(pairs[:5], rn.RIDGE[:5], strict=True)):
        z = old[:, t]
        grad = z @ d
        beta = grad / (penalty + z**2 @ h)
        k = (grad * beta).argmax()
        assert k == choices[r, 0]
        a = weights @ (z * d).T
        b = a / (penalty + weights @ (z**2 * h).T)
        win = (a * b).argmax(axis=1)
        coef = b[np.arange(N), win]
        prob = np.bincount(win, minlength=len(beta)) / N
        avg = np.bincount(win, weights=coef, minlength=len(beta)) / N
        u, v = old[:, q], new[:, q]
        original = beta[k] * v[k]
        shifts[0] += avg @ v - original
        shifts[1] += (prob * beta) @ v - original
        shifts[2] += avg @ (v - u) - beta[k] * (v[k] - u[k])
        shifts[3] -= original
        np.testing.assert_allclose((coef[:, None] * v[win, :10]).mean(0), avg @ v[:, :10], atol=1e-12, rtol=0)
        selected.append([int(k + 1), float(prob[k]), int(prob.argmax() + 1)])
    return np.vstack((offset[0], shifts)), selected


def panel(args, pairs, fold, path, truth=None):
    x, y, g, ids = args
    n = len(y)
    with np.load(path) as z:
        test = fold is None
        levels = 0 if test else int(fold.max() + 1)
        cv.equal(z["ids"], ids[n:] if test else ids[:n])
        raw, price = z["bases"], z["price"]
        if levels == 6:
            baseline, bills = ss.extras(*args, fold)
            raw, price = raw[1], price[1]
        else:
            baseline, bills = z["shift"], z["bill_estimate"]
        if not test:
            cv.equal(z["fold"], fold)
            rows = rn.signed_tariff.teachers("new", x, y, g, ids, fold)
        else:
            t, q = np.arange(n), np.arange(n, len(ids))
            design = np.c_[
                booking3_eval.inputs(x, g)[0],
                x.CabinNumber.to_numpy(),
                x.Side.eq("S").fillna(False).to_numpy(float),
            ]
            rows = [(t, q, booking3_eval.inner_teacher(design, g, y, t))]
            truth = z[ss.cn.NAMES[-1]]
        shifts = np.full((len(NAMES) + 1, len(baseline)), np.nan)
        choices = []
        for j, (t, q, teacher) in enumerate(rows):
            if not test:
                cv.equal(t, np.flatnonzero(fold != j))
                cv.equal(q, np.flatnonzero(fold == j))
            pos = q - n if test else q
            assert np.isnan(shifts[:, pos]).all()
            shifts[:, pos], pick = estimate(
                pairs, t, q, g, y[t], teacher, np.random.default_rng(SEED + 100 * levels + j)
            )
            choices.append(pick)
        assert np.isfinite(shifts).all()
        np.testing.assert_allclose(shifts[0], baseline, atol=1e-11, rtol=0)
        rates = np.array(choices)[:, :, 1].mean(0).tolist()
        print(levels, "retained", np.round(rates, 3), flush=True)
        probs = np.stack([ss.assemble(z, raw, price, s, bills)[-1] for s in shifts])
        np.testing.assert_allclose(probs[0], truth, atol=1e-10, rtol=0)
        cv.equal(probs[0] >= 0.5, truth >= 0.5)
        return (probs[0], probs[1:]), dict(mean_retained=rates, folds=choices)


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    fold, final, _, hashes = sc.inputs(y, g, ids)
    assert cv.b.sha256(CACHE) == json.loads((cv.REPORT / "full_roster.json").read_text())["sha256"]
    registered = x.Deck.notna().to_numpy(bool)
    cell = cv.at.profiles(x, g)[0]
    fixed, _ = rn.recover(x, ids)
    pairs = list(zip(*(rn.material(frame, g, cell, registered) for frame in (x, fixed)), strict=True))
    original = rn.nearby_services.inputs(x, g)
    for a, b in zip(rn.nearby_services.design(original), pairs[2:5], strict=True):
        cv.equal(a, b[0])
    cv.equal(rn.neighborhoods.solo_fields(x, cell)[0], pairs[0][0])
    deck, side, pos = original[:3]
    v = rn.f_density.density(pos, side, (cell == 0) & (np.bincount(g)[g] == 1), deck == "F")
    cv.equal(v[: rn.f_density.LIMIT], pairs[1][0])
    p6, a = panel(args, pairs, fold % 6, cv.OUT / "replay.npz", final[1])
    p12, b = panel(args, pairs, fold, tw.OUT / "replay.npz", final[2])
    (test, candidates), c = panel(args, pairs, None, CACHE)
    parts = [p6, p12]
    stats, ok = cv.up.sleep_propensity.assess(y, g, parts, NAMES)
    base = final[1:]
    wrong = ~((base >= 0.5) == y).any(0)

    def moving(p):
        w = np.clip((p - 0.45) / 0.1, 0, 1)
        return np.where(y, w, 1 - w)

    for j, key in enumerate(NAMES):
        p = np.stack([v[j] for _, v in parts])
        good = (p >= 0.5) == y
        r = stats[key]
        r.update(
            correct=good.sum(1).tolist(),
            common_rescued_both=int((wrong & good.all(0)).sum()),
            moving_gain=(moving(p) - moving(base)).sum(1).round(5).tolist(),
            test_flips=int(((candidates[j] >= 0.5) != (test >= 0.5)).sum()),
        )
        cv.equal(np.subtract(r["correct"], [7497, 7496]), np.subtract(r["fixed"], r["harmed"]))
        print(key, r["correct"], r["moving_gain"], r["common_rescued_both"], r["test_flips"], flush=True)
    main = stats[NAMES[0]]
    report = dict(
        protocol="057c6034",
        sources=hashes,
        seed=SEED,
        weights=N,
        fields=rn.FIELDS[:5],
        choice_columns=["initial_radius", "retained", "modal_radius"],
        selection=dict(six=a, twelve=b, test=c),
        results=stats,
        retain=bool(
            ok and min(np.subtract(main["correct"], [7497, 7496])) > 0 and min(main["moving_gain"]) > 0
        ),
        limits="Development labels shared across partitions. The teacher and features are held fixed during weighting. Changes are applied on the logit scale immediately before the price condition. No test labels.",
    )
    (cv.REPORT / "radius_weights.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
