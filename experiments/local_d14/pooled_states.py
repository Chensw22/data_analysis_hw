"""Pooled expense response fitting the two fare states together with transported labels."""

import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, log_expit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import peer_prices, europa_position
from experiments.local_d14.paired_tariffs import REPORT, ap, booking3, late_transfer, pa, sleep_propensity

NAMES = ("joint", "conditional", "fixed", "single", "anchors")


def design(x, g):
    assert "Transported" not in x
    z = peer_prices.features(x, g)[0][0]
    rows = np.flatnonzero(np.isfinite(z) & x.HomePlanet.notna().to_numpy())
    home = x.HomePlanet.iloc[rows].map(dict(zip(ap.HOME, range(3), strict=True))).to_numpy(int)
    ones = np.eye(3)[home]
    _, _, reg, pos, fee = europa_position.design(x, g)
    price = fee[rows] / 1000
    total = price[:, :2].sum(1)
    share = price[:, :2] / total[:, None]

    def by_home(mat):
        return (ones[:, :, None] * mat[:, None, :]).reshape(len(rows), -1)

    # Shared slopes are regularized on the same currency scale in all three populations.
    spend = np.c_[2 * price[:, :2], 0.75 * price[:, 2:], np.log1p(10 * price[:, :2]), share]
    common = reg[rows]
    X = np.c_[common, 0.55 * pos[rows], ones, spend, 0.5 * by_home(common), 0.25 * by_home(spend)]
    X = X[:, np.any(X != 0, axis=0)]
    age = x.Age.to_numpy()[rows]
    vip = x.VIP.eq("True").fillna(False).to_numpy(float)[rows]
    route = x.Destination.to_numpy()[rows]
    reg0 = np.c_[
        0.35 * (age < 18),
        0.35 * (age < 25),
        0.2 * (age - 30) / 15,
        0.3 * vip,
        0.3 * (route == "55 Cancri e"),
        0.3 * (route == "PSO J318.5-22"),
        0.3 * np.log(np.bincount(g)[g[rows]]),
    ]
    Z = np.c_[ones, reg0, by_home(reg0)]
    prior = logit(np.array([0.10, 0.05, 0.20]))[home]
    assert np.isfinite(X).all() and np.isfinite(Z).all()
    return rows, (X, Z, prior, z[rows])


def objective(beta, X, Z, prior, ratio, y, mode):
    width = X.shape[1]
    score = X @ beta[:width]
    sign = 2.0 * y - 1
    if mode == "single":
        ll = log_expit(sign * score)
        grad = X.T @ (expit(score) - y)
    else:
        gate = prior + Z @ beta[width:-1]
        gap = 3 * beta[-1]
        a = log_expit(sign * score)
        b = log_expit(sign * (score + gap)) + gate + ratio
        numer = np.logaddexp(a, b)
        norm = gate + ratio if mode == "conditional" else gate
        ll = numer - np.logaddexp(0, norm)
        posterior = expit(b - a)
        up = posterior * (expit(score + gap) - y)
        down = (1 - posterior) * (expit(score) - y)
        grad = np.r_[X.T @ (up + down), Z.T @ (expit(norm) - posterior), 3 * up.sum()]
    return 0.5 * beta @ beta - ll.sum(), grad + beta


def coefficients(arrays, t, y, mode):
    X, Z, prior, ratio = arrays
    if mode == "fixed":
        Z = Z[:, :0]
    if mode == "single":
        X = np.c_[X, ratio]
        start = np.zeros(X.shape[1])
        bounds = None
    else:
        start = np.r_[np.zeros(X.shape[1] + Z.shape[1]), 1.0]
        bounds = [(None, None)] * (len(start) - 1) + [(0, None)]
    opt = minimize(
        objective,
        start,
        args=(X[t], Z[t], prior[t], ratio[t], y, mode),
        jac=True,
        bounds=bounds,
        method="L-BFGS-B",
        options=dict(maxiter=1200, maxcor=25, ftol=1e-11),
    )
    assert opt.success, opt.message
    return opt.x, X, Z


def fit(arrays, t, q, y, mode):
    _, _, prior, ratio = arrays
    b, X, Z = coefficients(arrays, t, y, mode)
    s = X[q] @ b[: X.shape[1]]
    if mode == "single":
        return expit(s), None
    m = expit(prior[q] + ratio[q] + Z[q] @ b[X.shape[1] : -1])
    return (1 - m) * expit(s) + m * expit(s + 3 * b[-1]), round(float(3 * b[-1]), 4)


def panel(key, y, g, ids, fields, i, arrays):
    fold, p, _ = late_transfer.inputs(key, ids, g, len(y))
    out = np.full((len(NAMES), len(y)), np.nan)
    gaps = []
    for k in np.unique(fold):
        t = np.where(fold[i] != k)[0]
        q = np.where(fold[i] == k)[0]
        assert not np.intersect1d(g[i[t]], g[i[q]]).size
        gaps.append([])
        for j, mode in enumerate(NAMES[:-1]):
            out[j, i[q]], value = fit(arrays, t, q, y[i[t]], mode)
            if value is not None:
                gaps[-1].append(value)
        for field in fields.values():
            u = field[0][field[0] < len(y)]
            a, b = np.where(fold[u] != k)[0], np.where(fold[u] == k)[0]
            assert not np.intersect1d(g[u[a]], g[u[b]]).size
            scores, _ = pa.forecast(field, a, b, y[u[a]])
            out[-1, u[b]] = expit(scores[1])
    assert np.array_equal(np.flatnonzero(np.isfinite(out).all(0)), i)
    pred = out[:, i]
    assert np.all((pred > 0) & (pred < 1))
    correct = ((pred >= 0.5) == y[i]).sum(1).tolist()
    print(key, correct, "vs", int(((p[i] >= 0.5) == y[i]).sum()), gaps, flush=True)
    return pred, p[i], correct, gaps


def run():
    x, y, g, ids = booking3.load_manifest()
    rows, arrays = design(x, g)
    i = rows[rows < len(y)]
    assert len(i) == 4232
    fields = dict(pa.inputs(x, g))
    pred, base, correct, gaps = zip(
        *(panel(k, y, g, ids, fields, i, arrays) for k in late_transfer.PANELS), strict=True
    )

    def score(parts, arms):
        return sleep_propensity.assess(y[i], g[i], parts, arms)

    native, _ = score([(v[-1], v[:-1]) for v in pred], NAMES[:-1])
    changes, _ = score([(v[1], v[[0]]) for v in pred], ("joint",))
    full, ok = score(
        [(p, np.stack([0.5 * (p + v[0]), *v])) for v, p in zip(pred, base, strict=True)], ("half", *NAMES)
    )
    for report in (native, changes):
        ok = ok and all(report["joint"][metric][0] > 0 for metric in ("net", "log_gain"))
    d = dict(
        protocol="83c4fd0c",
        arms=NAMES,
        panels=late_transfer.PANELS,
        order=["mean", "lower", "upper"],
        n=len(i),
        correct=correct,
        gaps_joint_conditional_fixed=gaps,
        vs_anchor=native,
        vs_conditional=changes,
        vs_food=full,
        advance=bool(ok),
        limits="Different partitions reuse training outcomes. Joint likelihood is a working model using estimated density ratios.",
    )
    (REPORT / "pooled_states.json").write_text(json.dumps(d, indent=2) + "\n")


def opposed(out, base, food, reg, score, anchor, cell):
    different = (out[4] >= 0.5) != (base >= 0.5)
    keep = (food >= 0.5) == (base >= 0.5)
    np.testing.assert_array_equal(different & ~keep, (out[0] >= 0.5) != (base >= 0.5))
    chosen = different & keep
    vote = np.array([reg, score, anchor])
    confidence = np.where(base < 0.5, vote, 1 - vote)
    weak = confidence[:2].min(0)
    main = chosen & (weak >= 0.60)
    flags = [
        main,
        chosen,
        chosen & (weak >= 0.70),
        main & (confidence[2] >= 0.60),
        main & (abs(food - 0.5) > 0.30),
        main & (base < 0.5),
        main & (base >= 0.5),
        main & (cell < 2),
        main & (cell == 2),
        main & (cell == 3),
    ]
    return np.where(flags, out[4], base)


def opposition_report(y, g, panels, parts, off):
    keys = ("both_60", "any", "both_70", "three_60", "food_80", "up", "down", "Earth", "Mars", "Europa")
    metrics, ok = sleep_propensity.assess(y, g, parts, keys)
    main = metrics[keys[0]]
    support = np.sum([(v >= 0.5) != (b >= 0.5) for b, v in parts], axis=0)
    net = np.subtract(main["fixed"], main["harmed"])
    d = dict(
        protocol="be47ca2e",
        panels=panels,
        order=["mean", "lower", "upper"],
        arms=keys,
        results=metrics,
        unique_selected=(support > 0).sum(1).tolist(),
        in_all_three=(support == 3).sum(1).tolist(),
        test=off.sum(1).tolist(),
        advance=bool(ok and (net > 0).all() and min(main["by_split_log_gain"]) > 0),
        limits="Conditional on prior model disagreement. Selection has used the development labels and visible test features.",
    )
    assert d["test"][1] == 36
    print("net, test", net, d["test"], d["advance"])
    (REPORT / "opposed_prices.json").write_text(json.dumps(d, indent=2) + "\n")


def replay(disagreement=False):
    from experiments.local_d14 import aligned_agreement as aa, late_stable
    from experiments.local_d14.roster_contrasts import CACHE, profiles

    x, y, g, ids = booking3.load_manifest()
    n = len(y)
    cell = profiles(x, g)[0]
    rows, arrays = design(x, g)
    i = rows[rows < n]
    test = np.arange(len(i), len(rows))
    fields = dict(pa.inputs(x, g))
    digest = aa.ar.tables(x, g)[1]
    record = json.loads((REPORT / "aligned_agreement_test.json").read_text())
    old = json.loads((REPORT / "aligned_agreement.json").read_text())
    pooled = json.loads((REPORT / "pooled_states.json").read_text())
    names, best = late_stable.scored()
    aa.equal(names, ids[n:])
    change = np.where(np.isin(names, record["ids"]))[0]
    aa.equal(names[change], record["ids"])
    yes = np.asarray(record["up"], bool)
    aa.equal(yes, best[change] < 0.5)
    pos = np.searchsorted(rows, n + change)
    aa.equal(rows[pos], n + change)
    arms = ("pooled", "old", "both", "no_regional", "no_food")
    parts = []
    support = []
    for key in (*aa.ar.PANELS, *(k for k in late_transfer.PANELS if k not in aa.ar.PANELS), "test"):
        full = key == "test"
        check = key in aa.ar.PANELS
        if disagreement and not (check or full):
            continue
        if not (check or full):
            fold = late_transfer.inputs(key, ids, g, n)[0]
            for k in np.unique(fold):
                a = np.flatnonzero(fold[i] != k)
                support.append(fit(arrays, a, pos, y[i[a]], "joint")[0])
            continue
        fold, raw, stages, refs = aa.extra.source(key, x, y, g, ids)
        inner = aa.extra.refits(None, key, x, y, g, ids, fold, raw)
        root = refs["official" if full else "ranked"]
        base, _ = aa.extra.decisions(fold, stages, inner, root)
        lock = (base >= 0.5) != (root >= 0.5)
        paid = root
        if full:
            aa.equal(base >= 0.5, best >= 0.5)
            base = best
            with np.load(CACHE / "aligned.npz") as z:
                aa.equal(z["ids"], ids)
                paid = z["paid"][n:]
            with np.load(aa.ar.OUT / "test.npz") as z:
                for name, value in dict(
                    ids=ids, labels=y, digest=digest, checkpoint=booking3.WEIGHT, seed=441
                ).items():
                    aa.equal(z[name], value)
                reg = z["scores"][1]
            score = np.full(len(base), np.nan)
            score[rows[test] - n] = fit(arrays, np.arange(len(i)), test, y[i], "joint")[0]
            anchor = aa.prices(fields, g, np.arange(n), np.arange(n, len(g)), y, len(g))[0, n:]
        else:
            reg, score, anchor = np.full((3, n), np.nan)
            for k in np.unique(fold):
                t, q = np.where(fold != k)[0], np.where(fold == k)[0]
                a, h = np.where(fold[i] != k)[0], np.where(fold[i] == k)[0]
                with np.load(aa.ar.OUT / f"{key}{k}.npz") as z:
                    for name, value in aa.ar.specs(key, k, y, g, ids, cell, digest).items():
                        aa.equal(z[name], value)
                    aa.equal(z["q"], q[cell[q] < 4])
                    reg[z["q"]] = z["scores"][1]
                v, _ = fit(arrays, a, np.r_[h, pos], y[i[a]], "joint")
                score[i[h]] = v[: len(h)]
                support.append(v[len(h) :])
                anchor[q] = aa.prices(fields, g, t, q, y[t], n)[0, q]
            assert (
                int(((score[i] >= 0.5) == y[i]).sum())
                == pooled["correct"][late_transfer.PANELS.index(key)][0]
            )
        aa.equal(np.isfinite(score), np.isfinite(anchor))
        food = stages[-1]
        target = base < 0.5
        ok = ~lock & np.isfinite(score) & ((np.array([raw[0], raw[1], paid]) >= 0.5) != target).all(0)

        def use(*columns):
            v = np.array(columns)
            flip = ok & ((v >= 0.5) == target).all(0)
            return np.where(flip, v.mean(0), base)

        out = np.stack(
            [
                use(food, reg, score),
                use(food, reg, anchor),
                use(food, reg, anchor, score),
                use(food, score),
                use(reg, score),
            ]
        )
        if disagreement:
            out = opposed(out, base, food, reg, score, anchor, cell[n:] if full else cell[:n])
        if not full:
            parts.append((base, out))
    flips = (out >= 0.5) != (best >= 0.5)
    if disagreement:
        return opposition_report(y, g, aa.ar.PANELS, parts, flips)
    aa.equal(np.where(flips[1])[0], change)
    main, ok = sleep_propensity.assess(y, g, parts, arms)
    assert main["old"] == old["main"]["main"]
    delta, ok2 = sleep_propensity.assess(y, g, [(v[1], v[[0]]) for _, v in parts], ("pooled",))
    counts = np.sum([(v >= 0.5) != (b >= 0.5) for b, v in parts], axis=0)
    T = np.array(support)
    assert T.shape == (20, len(change))
    check = dict(
        previous=record["ids"],
        proposed_class=record["up"],
        probability=score[change].round(5).tolist(),
        refit_agreement=((T >= 0.5) == yes).sum(0).tolist(),
        flips=flips.sum(1).tolist(),
    )
    print(check)
    d = dict(
        protocol="d83a9052",
        panels=aa.ar.PANELS,
        arms=arms,
        order=["mean", "lower", "upper"],
        relative_base=main,
        relative_old=delta,
        unique_selected=(counts > 0).sum(1).tolist(),
        in_all_three=(counts == 3).sum(1).tolist(),
        test=check,
        advance=bool(ok and ok2),
        limits="The training sets overlap. The historical incumbent cannot be reconstructed exactly on training orders.",
    )
    (REPORT / "pooled_replay.json").write_text(json.dumps(d, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    with threadpool_limits(1):
        if "--opposed" in sys.argv:
            replay(True)
        elif "--replay" in sys.argv:
            replay()
        else:
            run()
