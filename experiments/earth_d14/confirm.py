"""Compare specialist one-sided forecasts against the planned third step.

Subgroups, direction and magnitude were inspected during development. The
second seed changes the sampled Earth support and model randomization.
No automated uploads, new labels or fitted stack on cross-fold outcomes.
"""

import json
from shutil import copyfile
from scipy.special import expit

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.earth_d14.evaluate import setup, predictions, assess
from experiments.earth_d14.worker import OUT, ART
from experiments.local_d14.evaluate import odds, SEEDS, ROOT, REPORT, compare, sha256
from experiments.local_d14.shortlist import archive
from experiments.zone_d14.assess import paired
from online_iteration_d11 import freeze
from experiments.zone_d14.paid import masks
from experiments.zone_d14.regional import routed_predictions
from experiments.zone_d14.run import data
from experiments.zone_d14.sequence import BILLS


def paths(earth, p, r, fee, eg):
    raw = earth[0]
    average = earth[:4].mean(0)
    base = odds(p)
    gap = average - base
    inputs = dict(raw=raw - base, average=gap, agree=np.minimum(raw - base, gap))
    designs = {}
    for tag, subset in [("all", 1), ("EG", eg)]:
        for name, h in inputs.items():
            designs[tag + "_" + name] = base + 0.75 * subset * np.maximum(h, 0)
        designs[tag + "_lower"] = base + 0.75 * subset * np.minimum(gap, 0)
        for name, w in [("half", 0.5), ("full", 1.0)]:
            designs[tag + "_" + name] = base + w * subset * np.maximum(gap, 0)
    # Keep the scheduled update for other planets. In the Earth comparison
    # restrict to the original scope and check three combinations.
    for prefix, b in [("11", base), ("12", base + fee)]:
        prior = b + 0.75 * eg * np.maximum(0, odds(r) - b)
        designs[prefix] = prior
        designs[prefix + "_second"] = prior + 0.75 * eg * np.maximum(0, average - prior)
        designs[prefix + "_both"] = b + 0.75 * eg * np.maximum(0, np.minimum(average, odds(r)) - b)
        designs[prefix + "_mean"] = b + 0.75 * eg * np.maximum(0, 0.5 * (average + odds(r)) - b)
    return designs


def compare_paths(s, dataset, regional, bills):
    ids, g, y, use, refs, splits = s
    n = len(y)
    up = masks(ids)[0]
    common = np.isfinite(refs["fold"]) & np.logical_and.reduce(
        [(refs[k] >= 0.5) != y for k in ("fold", "alt", "fresh")]
    )
    result = {}
    for key, p in refs.items():
        sel = slice(n, None) if key == "test" else slice(None, n)
        chosen = np.flatnonzero(use[sel] & np.isfinite(p))
        panel = p[chosen]
        paths_here = paths(
            dataset[key][:, chosen], panel, regional[key][chosen], bills[key][chosen], up[sel][chosen]
        )
        for name, logits in paths_here.items():
            pred = logits >= 0
            prior = name.split("_")[0]
            row = result.setdefault(name, {})
            delta = pred != (panel >= 0.5)
            if prior in ("11", "12"):
                # Evaluate only the incremental decision relative to the
                # same predecessor, never count its earlier gains.
                anchor = paths_here[prior]
                old = anchor >= 0
            else:
                old = panel >= 0.5
                anchor = odds(panel)
            if key == "test":
                row[key] = dict(changes=int(delta.sum()), vs_anchor=int((pred != old).sum()))
                if prior in ("11", "12"):
                    file = next((ART / "local_d14/shortlist").glob(prior + "_*.csv"))
                    np.testing.assert_array_equal(pd.read_csv(file).Transported.to_numpy()[chosen], old)
                continue
            truth = y[chosen]
            fixed = (pred == truth) & (old != truth)
            harmed = (pred != truth) & (old == truth)
            sign = 1 - 2 * truth.astype(int)
            gain = np.logaddexp(0, sign * anchor) - np.logaddexp(0, sign * logits)
            row[key] = dict(
                net=int(fixed.sum() - harmed.sum()),
                log_gain=round(float(gain.sum()), 3),
                shared_repaired=int((fixed & common[chosen]).sum()),
            )
    return result


def release(s, pooled, follow):
    ids, g, y, use, refs, splits = s
    n = len(y)
    eligible = use & masks(ids)[0]
    validation = {}
    for k, folds in splits.items():
        p = refs[k]
        target = pooled[k][:4].mean(0)
        ok = np.isfinite(p)
        rows = eligible[:n] & ok

        def shift(base, target=target, rows=rows):
            return np.where(rows, 0.75 * np.maximum(0, target - odds(base)), 0.0)

        d = shift(p)
        a = compare(y, p, d, np.flatnonzero(ok))
        a["fold_net"] = [compare(y, p, d, q)["net"] for q in folds]
        a["orders"] = paired(g, y, p, np.where(ok, d, np.nan))
        for key in ("net", "log_gain"):
            assert a[key] == follow["mean"]["EG_average"][k][key]
        a["seed_nets"] = [follow[seed]["EG_average"][k]["net"] for seed in ("441", "17771")]
        assert min(a["seed_nets"]) > 0 and a["log_gain"] > 0 and a["orders"]["net_without_best"] > 0
        if k in ("fold", "alt"):
            reassign = []
            for seed in SEEDS:
                with np.load(ART / f"local_d14/cal_{seed}.npz") as z:
                    np.testing.assert_array_equal(z["ids"], ids[:n])
                    h = expit(odds(p) + z["ref_" + k])
                reassign.append(compare(y, h, shift(h), np.flatnonzero(ok))["net"])
            assert min(reassign) > 0
            a["reassign"] = reassign
        validation[k] = a
    parent = refs["test"]
    target = pooled["test"][:4].mean(0)
    change = np.where(eligible[n:], 0.75 * np.maximum(0, target - odds(parent)), 0.0)
    assert np.isfinite(change).all()
    labels = odds(parent) + change >= 0
    prior = archive(ids[n:])
    peers = ART / "local_d14/shortlist"
    union = np.zeros(len(labels), bool)
    for file in peers.glob("*.csv"):
        if int(file.name[:2]) <= 14:
            table = pd.read_csv(file)
            np.testing.assert_array_equal(ids[n:], table.PassengerId)
            prior[file.stem] = table.Transported.to_numpy()
            union |= prior[file.stem] != (parent >= 0.5)
    assert union.sum() == 89 and not any(np.array_equal(v, labels) for v in prior.values())
    edits = labels != (parent >= 0.5)
    assert int(edits.sum()) == follow["mean"]["EG_average"]["test"]["changes"]
    test = dict(changed=int(edits.sum()), new_vs_14=int((edits & ~union).sum()))
    paths = [OUT / f"full_1_{seed}.npz" for seed in (441, 17771)]
    evidence = dict(
        reference="59789584",
        exploratory=True,
        method="For known Earth E/G payers, transfer 75% of the upward gap in log odds to a specialist averaging two seeds and four equal-bill views (original, FoodCourt/ShoppingMall swapped, Spa/VRDeck swapped and both). Do not stack with 11 or 12.",
        sources={str(path.relative_to(ROOT)): sha256(path) for path in paths},
        validation=validation,
        details="reports/local_d14/earth.json",
    )
    packet = dict(
        ids=ids[n:],
        parent=parent,
        recipe="increment",
        old=np.full(len(labels), 0.5),
        new=expit(change),
        weight=1.0,
    )
    name = freeze("earth", packet, evidence, batch="d14")
    file = ART / name / "submission.csv"
    np.testing.assert_array_equal(pd.read_csv(file).Transported, labels)
    out = peers / "15_earth.csv"
    copyfile(file, out)
    assert sha256(file) == sha256(out)
    review = dict(
        reference="59789584",
        candidate=name,
        sha256=sha256(out),
        file=str(out.relative_to(ROOT)),
        selection="Exploratory backup only. After the fee permutation screen, reviewed one-sided scopes, strengths and placements. The 17771 run repeats the exercise on the same labels. No queue change.",
        fresh="Equal logits of two trees, TabICL and ordinary Causilo on the four booking folds.",
        strong="Same four folds with 60% log-odds weight on regional Causilo and 40% on the fresh reference.",
        validation=validation,
        test=test,
        incremental_vs_scheduled={
            k: {p: r["net"] for p, r in rec.items() if p != "test"}
            for k, rec in follow["mean"].items()
            if k.startswith(("11_", "12_"))
        },
    )
    (REPORT / "earth.json").write_text(json.dumps(review, indent=2, allow_nan=False) + "\n")


def main():
    s = setup()
    ids, g, y, use, refs, splits = s
    n = len(y)
    first = predictions(s, 441, 1)
    second = predictions(s, 17771, 1)
    pooled = {k: (first[k] + second[k]) / 2 for k in first}
    screens = {}
    for tag, forecast in [("441", first), ("17771", second), ("mean", pooled)]:
        screens[tag] = assess(s, forecast)[0]
    core = routed_predictions(data())
    regional = {k: v[:n] for k, v in core.items()}
    regional["test"] = core["fold"][n:]
    bills = {k: np.zeros(len(v)) for k, v in refs.items()}
    for file in BILLS:
        with np.load(file) as z:
            np.testing.assert_array_equal(z["ids"], ids[n:])
            for part in ("fold", "alt", "test"):
                bills[part] += z[part if part != "test" else "delta"]
    fresh = np.full(n, np.nan)
    for k in range(4):
        with np.load(ART / f"replication_d14/fold{k}.npz") as z:
            bills["fresh"][z["q"]] = z["bills"]
        for c in range(6):
            with np.load(ART / f"replication_d14/regional_{k}_{c}.npz") as z:
                fresh[z["query"]] = z["p"]
    assert np.isfinite(fresh).all()
    regional["fresh"] = regional["strong"] = fresh
    bills["strong"] = bills["fresh"]
    follow = {}
    for tag, forecast in [("441", first), ("17771", second), ("mean", pooled)]:
        follow[tag] = compare_paths(s, forecast, regional, bills)
    for name, row in follow["mean"].items():
        print(name, [[arm[name][k]["net"] for k in splits] for arm in follow.values()], row["test"])
    release(s, pooled, follow)
    checks = dict(screen=screens, follow=follow)
    (OUT / "checks.json").write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
