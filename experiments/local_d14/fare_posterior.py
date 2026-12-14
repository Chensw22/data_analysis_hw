"""Test a conditional price mixture on Earth bills, preserving previously accepted decisions."""

import hashlib
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax, expit
from threadpoolctl import threadpool_limits

from experiments.bills_d14.fare_source import source
from experiments.local_d14 import (
    booking3,
    booking3_eval,
    extra_transfer,
    late_stable,
    signed_tariff,
    submit_replay,
)
from experiments.local_d14.roster_contrasts import CACHE, FEES, REPORT, odds

DIGEST = "ca24193e8ec13533e713f234c9a4315f1d05fc957924926b8be419e13d895f50"


def prices():
    path = CACHE / "price_counts.npz"
    if not path.exists():
        df = source()
        counts = np.unique(df.loc[df.pclass == 3, "fare"].to_numpy() * 100, return_counts=True)
        np.savez_compressed(path, Earth=np.array(counts))
    with np.load(path) as z:
        data = z["Earth"]
    assert hashlib.sha256(data.astype("<f8").tobytes()).hexdigest() == DIGEST
    return data


def evidence(x, shift):
    fare, count = prices()
    fare = fare + shift
    cost = x[FEES].to_numpy(float)
    length = (cost > 0).sum(1)
    bill = cost.sum(1) + 0.5 * length
    i = np.flatnonzero(x.HomePlanet.eq("Earth").fillna(False).to_numpy() & (bill > 0))
    b = bill[i]
    fine, big = np.mgrid[-1:2, -2:3].reshape(2, -1)
    mult = np.exp(0.0221 * fine + 0.11495 * big)
    sd = np.sqrt(length[i] / 12 + 0.2**2)

    def mass(r, sigma):
        diff = (b[:, None] - r * fare) / sigma[:, None]
        return np.exp(-0.5 * diff**2) @ (count / count.sum()) / sigma

    likelihood = np.column_stack([mass(r, sd) for r in mult] + [mass(1, b * 0.2)])
    rows = x.iloc[i]
    age = np.digitize(rows.Age.fillna(0), [1, 18, 25])
    registration = pd.get_dummies(rows[["Deck", "Destination"]].astype("string"), dummy_na=True, dtype=float)
    design = np.column_stack(
        [np.full(len(i), 4.0), registration, np.eye(4)[age], rows.BookingSize.to_numpy() > 1]
    )
    return i, likelihood, design, len(x)


def fit_prior(data, train=None):
    i, likelihood, design, _ = data
    keep = np.ones(len(i), bool) if train is None else np.isin(i, train)
    a, r = design[keep], likelihood[keep]

    def cost(theta):
        w = theta.reshape(a.shape[1], -1)
        prior = softmax(a @ w, axis=1)
        joint = prior * r
        norm = joint.sum(1)
        grad = a.T @ (prior - joint / norm[:, None])
        return -np.log(norm).sum() + 1.5 * (theta @ theta), grad.ravel() + 3 * theta

    result = minimize(
        cost, np.zeros(a.shape[1] * r.shape[1]), method="L-BFGS-B", jac=True, options=dict(maxiter=800)
    )
    assert result.success, result.message
    return softmax(design @ result.x.reshape(a.shape[1], -1), axis=1)


def features(data, train=None, *, with_log_density=False):
    i, likelihood, _, size = data
    prior = fit_prior(data, train)
    joint = prior * likelihood
    posterior = joint / joint.sum(1, keepdims=True)
    z = np.zeros((size, prior.shape[1]))
    z[i] = posterior - prior
    np.testing.assert_allclose(z.sum(1), 0, atol=1e-12)
    if with_log_density:
        return z, np.log(joint.sum(1))
    return z


def estimate(z, t, labels, teacher, q):
    a = z[t]
    hessian = a.T @ ((teacher * (1 - teacher))[:, None] * a)
    beta = np.linalg.solve(hessian + 8 * np.eye(a.shape[1]), a.T @ (labels - teacher))
    return z[q] @ beta


def baselines(key, x, y, g, ids):
    tag = "test" if key == "full" else key
    f, raw, stages, refs = extra_transfer.source(tag, x, y, g, ids)
    inner = extra_transfer.refits(None, tag, x, y, g, ids, f, raw)
    parents = {"ranked": refs["ranked"]} if tag != "test" else refs
    if key == "aligned":
        parents.update(extra_transfer.replicate(f, g, ids))
    pairs = {}
    for name, p in parents.items():
        best = extra_transfer.decisions(f, stages, inner, p)[0]
        locked = (p >= 0.5) != (best >= 0.5)
        pairs[name] = best, locked
    if key == "full":
        roster, official = late_stable.scored()
        np.testing.assert_array_equal(roster, ids[len(y) :])
        np.testing.assert_allclose(official, pairs["official"][0], atol=1e-12, rtol=0)
    return f, stages[-1], pairs, inner[:, -1]


def propose(best, locked, final, delta, require=True):
    d = np.where(locked, 0, delta)
    if require:
        d = np.where(((odds(best) + d) >= 0) == (final >= 0.5), d, 0)
    return np.where(d == 0, best, expit(odds(best) + d))


def recalibrate(x, g, z, t, labels, q):
    # The subset order matches the cached six food_density refits in extra_transfer.
    assert not np.intersect1d(g[t], g[q]).size and t.shape == labels.shape
    design = np.c_[
        booking3_eval.inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)
    ]
    shifts = []
    for opt in (dict(seed=submit_replay.SEED), dict(macro=True)):
        f = booking3.partition(g[t], len(t), **opt)
        for k in range(3):
            use = f != k
            a = t[use]
            teacher = booking3_eval.inner_teacher(design[a], g[a], labels[use], np.arange(len(a)))
            shifts.append(estimate(z, a, labels[use], teacher, q))
    return np.stack(shifts)


def votes(pair, inner, shifts):
    assert inner.shape == shifts.shape == (6, len(pair[0]))
    result = propose(*pair, inner, shifts)
    return (result >= 0.5) != (pair[0] >= 0.5)


def stability():
    x, y, g, ids = booking3.load_manifest()
    n = len(y)
    z = features(evidence(x, 0))
    original = json.loads((REPORT / "fare_posterior.json").read_text())
    result = dict(
        protocol="576454f",
        panels={},
        reference="59849904",
        limits="All panels reuse outcomes. The base probabilities and unsupervised prior are fixed during the inner refits. Only the official set uses the scored reference.",
    )
    for key in (*extra_transfer.KEYS, "full"):
        f, final, pairs, inner = baselines(key, x, y, g, ids)
        delta = np.full(len(f), np.nan)
        shifts = np.full_like(inner, np.nan)
        for k, (t, q, teacher) in enumerate(signed_tariff.teachers(key, x, y, g, ids, f)):
            loc = np.flatnonzero(f == k)
            np.testing.assert_array_equal(q, loc + (n if key == "full" else 0))
            np.testing.assert_array_equal(t, np.arange(n) if key == "full" else np.flatnonzero(f != k))
            delta[loc] = estimate(z, t, y[t], teacher, q)
            shifts[:, loc] = recalibrate(x, g, z, t, y[t], q)
            print(key, k, len(q), flush=True)
        assert np.isfinite(shifts).all() and np.isfinite(delta).all()
        for name, pair in pairs.items():
            best, locked = pair
            main = propose(*pair, final, delta)
            changed = (main >= 0.5) != (best >= 0.5)
            vote = votes(pair, inner, shifts)
            count = vote.sum(0)
            kept = changed & (count >= 4)
            sibling = changed & (vote[:3].sum(0) >= 2) & (vote[3:].sum(0) >= 2)
            assert not np.any(changed & locked) and not np.any(sibling & ~kept)
            pred = np.where(kept, main, best)
            row = dict(histogram=np.bincount(count[changed], minlength=7).tolist())
            if key == "full":
                assert row["histogram"] == original["test"]["support_histogram"]
                result["test"] = dict(
                    **row,
                    changed=int(kept.sum()),
                    up=int(np.sum(kept & (best < 0.5))),
                    both=int(sibling.sum()),
                    unanimous=int(np.sum(changed & (count == 6))),
                    overlap_first_four=extra_transfer.overlap(ids[n:], kept),
                )
                print(result["test"], flush=True)
                continue
            assert booking3_eval.summary(y, g, f, best, main) == original["panels"][key][name]["main"]
            row.update(booking3_eval.summary(y, g, f, best, pred))
            for label, mask in (
                ("dropped", changed & ~kept),
                ("unanimous", changed & (count == 6)),
                ("both", sibling),
                ("up", kept & (best < 0.5)),
                ("down", kept & (best >= 0.5)),
            ):
                fixed = int(np.sum(mask & ((main >= 0.5) == y)))
                row[label] = [fixed, int(mask.sum()) - fixed]
            result["panels"].setdefault(key, {})[name] = row
            print(key, name, row["fixed"], row["harmed"], row["by_fold"], row["dropped"], flush=True)
    (REPORT / "fare_stability.json").write_text(json.dumps(result, indent=2) + "\n")


def run():
    x, y, g, ids = booking3.load_manifest()
    n = len(y)
    assert "Transported" not in x and (x.BookingSize.to_numpy() == np.bincount(g)[g]).all()
    design = evidence(x, 0)
    variants = dict(main=features(design), plus=features(evidence(x, 16)), minus=features(evidence(x, -16)))
    results = dict(
        protocol="b2477f8",
        price_digest=DIGEST,
        rows=len(design[0]),
        panels={},
        limits="Development data were used for prior choices. Only the full prediction uses 59849904. Log gains with agreement are for gated probability updates; changes count flips only.",
    )
    for key in (*extra_transfer.KEYS, "full"):
        f, final, pairs, inner = baselines(key, x, y, g, ids)
        deltas = {k: np.full(len(f), np.nan) for k in (*variants, "train")}
        for k, (t, q, p) in enumerate(signed_tariff.teachers(key, x, y, g, ids, f)):
            assert not np.intersect1d(g[t], g[q]).size and t.shape == p.shape
            loc = np.flatnonzero(f == k)
            np.testing.assert_array_equal(t, np.arange(n) if key == "full" else np.flatnonzero(f != k))
            np.testing.assert_array_equal(q, loc + (n if key == "full" else 0))
            for name, z in {**variants, "train": features(design, t)}.items():
                deltas[name][loc] = estimate(z, t, y[t], p, q)
        assert np.isfinite(list(deltas.values())).all()
        deltas["unrestricted"] = deltas["main"]
        for name, (best, locked) in pairs.items():
            trials = {j: propose(best, locked, final, d, j != "unrestricted") for j, d in deltas.items()}
            assert all(np.array_equal(p[locked], best[locked]) for p in trials.values())
            if key == "full":
                support = votes((best, locked), inner, recalibrate(x, g, variants["main"], t, y[t], q)).sum(0)
                changes = {j: (v >= 0.5) != (best >= 0.5) for j, v in trials.items()}
                main = changes["main"]
                results["test"] = dict(
                    changed={j: int(v.sum()) for j, v in changes.items()},
                    up=int(np.sum(main & (best < 0.5))),
                    support_histogram=np.bincount(support[main], minlength=7).tolist(),
                    retained_with_train_prior=int(np.sum(main & changes["train"])),
                    overlap_first_four=extra_transfer.overlap(ids[n:], main),
                )
                print(results["test"], flush=True)
            else:
                stats = results["panels"].setdefault(key, {})[name] = {
                    j: booking3_eval.summary(y, g, f, best, v) for j, v in trials.items()
                }
                print(key, name, [(j, v["net"], v["log_gain"]) for j, v in stats.items()], flush=True)
    (REPORT / "fare_posterior.json").write_text(json.dumps(results, indent=2) + "\n")


def displacements():
    from experiments.local_d14.evaluate import compare
    from experiments.local_d14.roster_contrasts import ART

    x, y, g, ids = booking3.load_manifest()
    n = len(y)
    full = json.loads((REPORT / "fare_posterior.json").read_text())
    panels = {}
    for key in extra_transfer.KEYS:
        f, final, pairs, _ = baselines(key, x, y, g, ids)
        bank = list(signed_tariff.teachers(key, x, y, g, ids, f))
        panels[key] = bank, final, pairs["ranked"]
    rng = np.random.default_rng(20270121)
    shifts = rng.integers(3, 33, (63, 132)) * rng.choice([-1, 1], (63, 132))
    observed = features(evidence(x, 0))

    def score(z, check=False):
        sums = []
        for key, (bank, final, pair) in panels.items():
            base = pair[0]
            d = np.full(n, np.nan)
            for t, q, p in bank:
                d[q] = estimate(z, t, y[t], p, q)
            assert np.isfinite(d).all()
            row = []
            for name in ("unrestricted", "main"):
                pred = propose(*pair, final, d, name == "main")
                delta = odds(pred) - odds(base)
                a = compare(y, base, delta, np.arange(n))
                if check:
                    b = full["panels"][key]["ranked"][name]
                    assert all(a[k] == b[k] for k in a)
                row.extend([a["log_gain"], a["net"]])
            sums.append(row)
        return np.sum(sums, axis=0).round(3)

    actual = score(observed, True)
    controls = []
    for j, shift in enumerate(shifts):
        controls.append(score(features(evidence(x, shift))))
        if (j + 1) % 10 == 0:
            print(j + 1, flush=True)
    details = {}
    for j, name in enumerate(
        ("no_agreement_log_gain", "no_agreement_net", "agreement_log_gain", "agreement_net")
    ):
        values = np.array(controls)[:, j]
        details[name] = dict(
            observed=float(actual[j]),
            equal_or_higher=int((values >= actual[j]).sum()),
            range=np.quantile(values, [0, 0.5, 0.95, 1]).round(3).tolist(),
        )
    with np.load(CACHE / "aligned.npz") as data:
        np.testing.assert_array_equal(data["ids"], ids)
        ranked = data["paid"][n:]
    f, final, pairs, _ = baselines("full", x, y, g, ids)
    pair = pairs["official"]
    t, q, p = next(signed_tariff.teachers("full", x, y, g, ids, f))
    trial = propose(*pair, final, estimate(observed, t, y, p, q))
    alt = propose(*pair, final, estimate(features(evidence(x, 0), t), t, y, p, q))
    changes = (trial >= 0.5) != (pair[0] >= 0.5)
    prior = pd.read_csv(ART / "proposal_d14_extra_relaxed/submission.csv")
    np.testing.assert_array_equal(prior.PassengerId, ids[n:])
    test = dict(
        changes=int(changes.sum()),
        up=int(np.sum(changes & (trial >= 0.5))),
        raw_already_agrees=int(np.sum(changes & ((ranked >= 0.5) == (trial >= 0.5)))),
        common_train=int(np.sum(changes & ((alt >= 0.5) == (trial >= 0.5)))),
        overlaps=full["test"]["overlap_first_four"]
        + [
            int(np.sum(changes & pair[1])),
            int(np.sum(changes & (prior.Transported.to_numpy() == (trial >= 0.5)))),
        ],
    )
    assert (
        test["changes"] == full["test"]["changed"]["main"]
        and test["common_train"] == full["test"]["retained_with_train_prior"]
    )
    results = dict(
        protocol="f583523",
        seed=20270121,
        count=len(shifts),
        limits="Each measure sums six panels on the same rows. The range lists min, median, 95th percentile, maximum. No price changes from these placebos enter predictions.",
        results=details,
        test=test,
    )
    print(results, flush=True)
    (REPORT / "fare_placebo.json").write_text(json.dumps(results, indent=2) + "\n")


def export():
    """Rebuild full-training predictions before freezing the agreed fare change."""
    from experiments.local_d14.roster_contrasts import ROOT, sha256
    from online_iteration_d11 import freeze

    x, y, g, ids = booking3.load_manifest()
    n = len(y)
    assert "Transported" not in x and not np.intersect1d(g[:n], g[n:]).size
    f, final, pairs, _ = baselines("full", x, y, g, ids)
    best, locked = pairs["official"]
    t, q, teacher = next(signed_tariff.teachers("full", x, y, g, ids, f))
    design = np.c_[
        booking3_eval.inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)
    ]
    fresh = booking3_eval.inner_teacher(design[t], g[t], y[t], np.arange(len(t)))
    np.testing.assert_allclose(fresh, teacher, atol=1e-12, rtol=0)
    _, raw, _, _ = extra_transfer.source("test", x, y, g, ids)
    stages = submit_replay.predict(x, g, ids, t, y[t], q, raw)
    np.testing.assert_allclose(stages["food_density"], final, atol=1e-11, rtol=0)
    z = features(evidence(x, 0))
    delta = estimate(z, t, y[t], fresh, q)
    pred = propose(best, locked, final, delta)
    changed = (pred >= 0.5) != (best >= 0.5)
    np.testing.assert_array_equal(pred[locked], best[locked])
    np.testing.assert_array_equal(pred[changed] >= 0.5, final[changed] >= 0.5)
    reports = [REPORT / f"fare_{k}.json" for k in ("posterior", "stability", "placebo")]
    original, stability, control = [json.loads(path.read_text()) for path in reports]
    stats = [row["main"] for panel in original["panels"].values() for row in panel.values()]
    assert len(stats) == 11 and all(r["net"] > 0 and r["log_gain"] > 0 for r in stats)
    assert all(v["equal_or_higher"] == 0 for v in control["results"].values())
    assert locked.sum() == 24 and changed.sum() == control["test"]["changes"] == 10
    assert np.sum(changed & (pred >= 0.5)) == control["test"]["up"] == 4
    packet = dict(
        ids=ids[q],
        parent=best,
        old=best,
        new=pred,
        weight=1.0,
        recipe="increment",
        locked=locked,
        final=final,
        delta=delta,
    )
    selection = dict(
        reference="59849904",
        protocols=[original["protocol"], stability["protocol"], control["protocol"]],
        method="Joint Earth price posterior residual update. Preserve the previous 24 decisions and require agreement with food_density. No additional refit threshold.",
        exploratory=True,
        limits="All splits reuse training labels. The 11 local references are proxies. Four of the ten test changes have at least four refit votes.",
        price_digest=DIGEST,
        test=control["test"],
        sources={str(path.relative_to(ROOT)): sha256(path) for path in reports},
    )
    return freeze("fare_posterior", packet, selection, batch="d14")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stability", action="store_true")
    mode.add_argument("--controls", action="store_true")
    mode.add_argument("--export", action="store_true")
    opt = parser.parse_args()
    with threadpool_limits(1):
        if opt.export:
            export()
        elif opt.controls:
            displacements()
        elif opt.stability:
            stability()
        else:
            run()
