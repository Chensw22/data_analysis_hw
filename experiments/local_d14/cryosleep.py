"""Test pooling E-deck Mars sleepers with the larger Earth G cohort."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.earth_d14.worker import FEES, load_manifest, split
from experiments.local_d14.complete import CACHE, stats
from experiments.local_d14.evaluate import ART, REPORT, odds, compare
from experiments.local_d14.small_charges import deltas, export
from experiments.local_d14.shortlist import archive
from experiments.roster_cells_d14.worker import profiles
from experiments.roster_cells_d14.audit import audit
from experiments.zone_d14.assess import paired
from scored_neighborhood_incumbent import adjustments, proxy


def groups(x, g):
    planet = x.HomePlanet.fillna(x.HomePlanet.groupby(g).transform("first"))
    sleeping = x.CryoSleep.eq("True") & x.Age.fillna(27).ge(13)
    target = (sleeping & planet.eq("Mars") & x.Deck.eq("E")).to_numpy(bool, na_value=False)
    source = (sleeping & planet.eq("Earth") & x.Deck.eq("G")).to_numpy(bool, na_value=False)
    assert not (target & source).any()
    assert not x.loc[target | source, FEES].gt(0).any(axis=None)
    star = x.Side.eq("S").to_numpy(bool, na_value=False)
    near = x.Destination.eq("TRAPPIST-1e").to_numpy(bool, na_value=False)
    return target, source, 2 * star.astype(int) + near


def estimate(design, t, q, y, g, weight=20, mode="transfer"):
    target, source, code = design
    assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
    if mode == "side_only":
        code = code // 2
    dim = code.max() + 1
    a = t[source[t]]
    b = t[target[t]]
    donor = (np.bincount(code[a], weights=y[a], minlength=dim) + 1) / (
        np.bincount(code[a], minlength=dim) + 2
    )
    if mode == "neutral":
        donor = np.full(dim, 0.5)
    elif mode == "reversed":
        donor = donor[np.arange(dim) ^ 2]
    mass = np.ones(len(b))
    if mode == "booking":
        mass = 1 / np.bincount(g[b])[g[b]]
    positive = np.bincount(code[b], weights=mass * y[b], minlength=dim)
    total = np.bincount(code[b], weights=mass, minlength=dim)
    rates = (positive + weight * donor) / (total + weight)
    return rates[code[q]]


def evaluate(base, y, g, active, forecast, weight=1.0):
    n = len(y)
    use = active[:n] & np.isfinite(base[:n])
    assert np.isfinite(forecast[:n][use]).all()
    delta = np.where(use, weight * (odds(forecast[:n]) - odds(base[:n])), 0.0)
    stats = compare(y, base, delta, np.flatnonzero(use))
    stats["active"] = int(use.sum())
    stats["paired"] = paired(g, y, base[:n], np.where(np.isfinite(base[:n]), delta, np.nan))
    return stats


def predict(design, y, g, key, weight=20, mode="transfer"):
    len(y)
    out = np.full(len(g), np.nan)
    for j in range(4 if key == "fresh" else 5):
        t, q = split(f"{key}{j}")
        q = q[design[0][q]]
        assert np.isnan(out[q]).all()
        out[q] = estimate(design, t, q, y, g, weight, mode)
    t, q = split("full")
    q = q[design[0][q]]
    out[q] = estimate(design, t, q, y, g, weight, mode)
    if key != "fold":
        np.testing.assert_array_equal(np.isfinite(out), design[0])
    return out


def sensitivity(design, y, g, p):
    # Only the four-cell readout changes. The reference stays fixed.
    n = len(y)
    active = design[0][:n]
    _, code = np.unique(g[:n], return_inverse=True)
    rng = np.random.default_rng(20261215)
    result = []
    test = np.flatnonzero(design[0][n:]) + n
    full = estimate(design, np.arange(n), test, y, g)
    disagree = np.zeros(len(test), int)
    for _ in range(100):
        fold = (rng.permutation(code.max() + 1) % 4)[code]
        pred = np.full(n, np.nan)
        for k in range(4):
            t = np.flatnonzero(fold != k)
            q = np.flatnonzero((fold == k) & active)
            pred[q] = estimate(design, t, q, y, g)
            disagree += (estimate(design, t, test, y, g) >= 0.5) != (full >= 0.5)
        assert np.isfinite(pred[active]).all()
        row = compare(y, p, odds(pred) - odds(p[:n]), np.flatnonzero(active))
        result.append([row["net"], row["log_gain"]])
    v = np.array(result)
    return dict(
        repetitions=len(v),
        test_refits=4 * len(v),
        test_invariant=int((disagree == 0).sum()),
        test_worst_disagreements=int(disagree.max()),
        positive_net=int((v[:, 0] > 0).sum()),
        positive_log_gain=int((v[:, 1] > 0).sum()),
        net_and_log_gain_quantiles=np.quantile(v, [0, 0.1, 0.5, 0.9, 1], axis=0).tolist(),
    )


def run():
    x, y, g, ids = load_manifest()
    n = len(y)
    design = groups(x, g)
    target, source, code = design
    shifts = deltas(ids, y, g, profiles(x, g)[0])[0]
    with np.load(CACHE / "predictions.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        mixed = expit(odds(z["control_paid_pool"]) + shifts["mean"]["small_half"])
    with np.load(ART / "local_d14/reference.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        old = z["primary"]
    i, labels, prior, known, _ = proxy(True)
    np.testing.assert_array_equal(i, ids)
    np.testing.assert_array_equal(labels, y)
    other = expit(odds(prior) + adjustments(ids, prior, True))
    np.testing.assert_array_equal(np.isfinite(other[:n]), known)
    mapping = dict(
        mixed_four=("fresh", mixed), mixed_five=("alt", mixed), legacy=("fold", old), alternate=("alt", other)
    )
    strict = CACHE / "aligned.npz"
    with np.load(strict) as z:
        for key, value in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[key], value)
        mapping["aligned"] = ("fresh", z["refined"])
    _, rerouted = audit()
    mapping["rerouted"] = ("fold", rerouted)
    pred = {k: predict(design, y, g, k) for k in ["fresh", "alt", "fold"]}
    report = dict(
        protocol="Age 13+ or missing, CryoSleep True, route missing planet by first known within booking. Mars E target and Earth G source. Group by side and TRAPPIST vs other (includes missing). Posterior mean for Mars initialized by 20 pseudo-observations from the Earth rate with Laplace smoothing. All counts exclude target bookings.",
        limits="Cohort and prior selected on reused development labels. The 100 additional splits refit only the four-cell rule. The mixed reference uses multiple partitions. Historical runs only assess sensitivity to the online base. Unscheduled.",
        train_active=int(target[:n].sum()),
        test_active=int(target[n:].sum()),
        source_active=int(source[:n].sum()),
        results={},
        controls={},
    )
    for key, (part, p) in mapping.items():
        report["results"][key] = evaluate(p, y, g, target, pred[part])
    print("net", {k: (r["net"], r["log_gain"]) for k, r in report["results"].items()})
    for param in (5, 10, 40, 80, "neutral", "reversed", "booking", "side_only"):
        variants = {
            key: predict(
                design, y, g, key, **({"weight": param} if isinstance(param, int) else {"mode": param})
            )
            for key in pred
        }
        report["controls"][str(param)] = {
            key: [stat["net"], stat["log_gain"]]
            for key, (part, p) in mapping.items()
            for stat in [evaluate(p, y, g, target, variants[part])]
        }
    report["resplits"] = sensitivity(design, y, g, mixed)
    print(report["resplits"])
    v = (pred["fresh"] + pred["alt"]) / 2
    np.testing.assert_allclose(v[n:], pred["fold"][n:], rtol=0, atol=0)
    chosen = np.where(target, v, mixed)
    report["local"] = stats(y, g, mixed, chosen)
    report["local"]["paired"] = evaluate(mixed, y, g, target, v)["paired"]
    tight = mapping["aligned"][1]
    final = np.where(target, pred["fresh"], tight)
    report["aligned"] = stats(y, g, tight, final)
    np.testing.assert_array_equal(final[n:] >= 0.5, chosen[n:] >= 0.5)
    report["cells"] = []
    for j in range(4):
        train = target[:n] & (code[:n] == j)
        held = target[n:] & (code[n:] == j)
        rates = np.unique(v[n:][held])
        assert len(rates) == 1
        report["cells"].append(
            dict(
                side="PS"[j // 2],
                trappist=bool(j % 2),
                train=int(train.sum()),
                positive=int(y[train].sum()),
                test=int(held.sum()),
                probability=float(rates[0]),
            )
        )
    np.savez_compressed(CACHE / "charges_sleep.npz", ids=ids, y=y, group=g, chosen=chosen, aligned=final)
    test = old[n:] >= 0.5
    original = pd.read_csv(ART / "proposal_d13_neighborhood/submission.csv")
    np.testing.assert_array_equal(original.PassengerId, ids[n:])
    np.testing.assert_array_equal(original.Transported, test)
    report["local"]["export"] = export("charges_sleep", ids[n:], chosen[n:], test)
    # Keep the official-parent sensitivity copy outside the automated queue.
    routed = np.where(target[n:], v[n:], old[n:])
    proposed = routed >= 0.5
    previous = archive(ids[n:])
    shortlist = list((ART / "local_d14/shortlist").glob("*.csv"))
    overlap = np.zeros(4277, bool)
    for file in shortlist:
        candidate = pd.read_csv(file)
        np.testing.assert_array_equal(candidate.PassengerId, ids[n:])
        overlap |= (proposed != test) & (candidate.Transported.to_numpy() != test)
    assert not any(np.array_equal(proposed, values) for values in previous.values())
    report["fallback"] = export("mars_on_official", ids[n:], routed, test)
    report["fallback"].update(
        prior_submissions=len(previous),
        shortlist=len(shortlist),
        shared_changes=int(overlap.sum()),
        new_changes=int(np.sum((proposed != test) & ~overlap)),
    )
    print(report["local"], report["fallback"])
    (REPORT / "cryosleep.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
