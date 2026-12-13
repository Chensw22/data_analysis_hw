"""Conditional bill diversity on deck F, measured using the observed budget.

Two independent currency draws can hit distinct services in the same family,
or hit distinct families. The two probabilities sum to Gini-Simpson diversity.
Compare the established 2+3 grouping against every other 2+3 partition, using
the same population, mass transform and logit shift. This is an adaptive
screen on reused booking splits. No labels are fit to a passenger.
"""

import json
import resource
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.local_d14.evaluate import ART, MODELS, ROOT, SEEDS, compare, odds
from experiments.local_d14.shortlist import archive
from experiments.zone_d14.run import FEES, data, get_rows

OUT = ART / "concentration_d14"
PAIR = (1, 2)


def signals(ids, g):
    cols = ["PassengerId", "HomePlanet", "Cabin", *FEES]
    df = pd.concat(
        [pd.read_csv(ROOT / f"data/official/{k}.csv", usecols=cols) for k in ("train", "test")],
        ignore_index=True,
    )
    np.testing.assert_array_equal(df.PassengerId, ids)
    cash = df[FEES].fillna(0).to_numpy()
    use = df.Cabin.str[0].eq("F").to_numpy() & (cash.sum(1) > 0)
    count = (cash > 0).sum(1)
    both = (cash[:, PAIR].sum(1) > 0) & (cash[:, [0, 3, 4]].sum(1) > 0)
    scopes = {
        "all": use,
        "Earth": use & df.HomePlanet.eq("Earth").to_numpy(),
        "Mars": use & df.HomePlanet.eq("Mars").to_numpy(),
        "full": use & df[FEES].notna().all(axis=1).to_numpy(),
        "multi": use & (count >= 3),
        "mixed": use & both,
        "solo": use & (np.bincount(g)[g] == 1),
    }
    controls = {"count": use * (count - 2) / 3}
    arms = {}
    for power in (0.5, 0.75, 1.0, 1.25, 1.5):
        mass = cash**power
        share = mass / np.maximum(1, mass.sum(1)[:, None])
        hhi = (share * share).sum(1)

        def capture(pair, share=share):
            rest = [i for i in range(5) if i not in pair]
            left = share[:, pair]
            right = share[:, rest]
            a = 2 * left[:, 0] * left[:, 1]
            b = 2 * (right[:, 0] * right[:, 1] + right[:, 1] * right[:, 2] + right[:, 0] * right[:, 2])
            return a, b

        a, b = capture(PAIR)
        cross = 2 * share[:, PAIR].sum(1) * share[:, [0, 3, 4]].sum(1)
        np.testing.assert_allclose((a + b + cross)[use], 1 - hhi[use], atol=1e-12)
        if power == 1:
            controls.update(
                {
                    k: use * z
                    for k, z in {
                        "diversity": 1 - hhi,
                        "retail": a,
                        "personal": b,
                        "cross": cross,
                        "signed": a - b,
                        "peak": 1 - share.max(1),
                        "low": 0.35 - 0.5 * hhi,
                        "center": 0.6 - hhi,
                        "half": 0.5 - hhi,
                    }.items()
                }
            )
        parts = {f"{i}{j}": sum(capture((i, j))) for i, j in combinations(range(5), 2)}
        for group, scope in scopes.items():
            if power != 1 and group != "all":
                continue
            for w in (0.5, 1.0, 1.5):
                key = f"{group}_{power:g}_{w:g}"
                arms[key] = {pair: w * scope * val for pair, val in parts.items()}
    return scopes, controls, arms


def replication_partition(ids, g, n):
    p = np.full(n, np.nan)
    parts = []
    for i in range(4):
        with np.load(ART / f"replication_d14/fold{i}.npz") as z:
            q, t = z["q"], z["t"]
            np.testing.assert_array_equal(z["ids"], ids[q])
            assert not np.intersect1d(g[q], g[t]).size and np.isnan(p[q]).all()
            p[q] = expit(odds(z["pred"]).mean(0))
            parts.append(q)
    assert np.isfinite(p).all()
    return p, parts


def overlap(ids, y, refs, d):
    """Test incremental benefit over the three F-payer corrections in 01–10."""
    n = len(y)
    base = refs["fold"][n:]
    fields = ("fold", "alt", "delta")
    cache = {}
    for key in ("censor", "retail", "party", "local"):
        with np.load(ART / (MODELS[key] + ".npz")) as z:
            np.testing.assert_array_equal(z["ids"], ids[n:])
            cache[key] = {k: z[k] for k in fields}
    for seed in SEEDS:
        with np.load(ART / f"local_d14/bills_{seed}.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[n:])
            cache[seed] = {k: z[k].sum(axis=1) for k in fields}
    bills = {k: cache["retail"][k] + cache["censor"][k] for k in fields}
    pooled = {k: np.mean([bills[k]] + [cache[seed][k] for seed in SEEDS], 0) for k in fields}
    stack = {k: bills[k] + cache["party"][k] + cache["local"][k] for k in fields}
    bills["fresh"] = np.full(n, np.nan)
    for j in range(4):
        with np.load(ART / f"replication_d14/fold{j}.npz") as z:
            bills["fresh"][z["q"]] = z["bills"]
    assert np.isfinite(bills["fresh"]).all()
    results = {}
    for key, shift in [("01", bills), ("03", stack), ("04", pooled)]:
        table = pd.read_csv(next((ART / "local_d14/shortlist").glob(key + "*.csv")))
        old = table.Transported.to_numpy()
        adjust = odds(base) + shift["delta"]
        np.testing.assert_array_equal(adjust >= 0, old)
        change = (adjust + d[n:] >= 0) != old
        results[key] = {
            part: compare(y, expit(odds(p[:n]) + shift[part]), d, np.flatnonzero(np.isfinite(p[:n])))
            for part, p in refs.items()
            if part in shift
        }
        results[key]["changed_ids"] = ids[n:][change].tolist()
    return results, bills


def measure(labels, z, updates):
    """Return net correct and summed log likelihood gain, once per row of updates."""
    moved = z + updates
    sign = np.where(labels, -1, 1)
    net = ((moved >= 0) == labels).sum(axis=1) - ((z >= 0) == labels).sum()
    gain = np.logaddexp(0, sign * z).sum() - np.logaddexp(0, sign * moved).sum(axis=1)
    return net, gain


def calibration_check(y, refs, bills, scope, controls, d):
    """Descriptive checks only. Shuffle the fixed shift among Earth F payers."""
    seed, repeats = 141229, 1000
    rng = np.random.default_rng(seed)
    report = {
        "seed": seed,
        "permutations": repeats,
        "method": "Equal mean logit shift and passenger shuffles within observed count, total diversity (zero and 20 equal width bins), or both. Tail counts include ties. Same shuffles for 59789584 and 01, no adjustments for screening.",
    }
    for part, p in refs.items():
        q = np.flatnonzero(scope[: len(y)] & np.isfinite(p[: len(y)]))
        value = d[q]
        count = np.rint(3 * controls["count"][q] + 2).astype(int)
        diversity = np.ceil(20 * controls["diversity"][q]).astype(int)
        assert np.all((count == 1) == (diversity == 0))
        constant = np.full(len(q), value.mean())
        logits = {"reference": odds(p[q]), "01": odds(expit(odds(p[q]) + bills[part][q]))}
        row = {"rows": len(q), "mean_shift": float(value.mean())}
        truth = {}
        for name, z in logits.items():
            net, gain = measure(y[q], z, np.stack([value, constant]))
            row[name] = {
                "real": {"net": int(net[0]), "log_gain": round(float(gain[0]), 3)},
                "constant": {"net": int(net[1]), "log_gain": round(float(gain[1]), 3)},
            }
            truth[name] = (net[0], gain[0])
        for label, code in [("count", count), ("diversity", diversity), ("joint", 100 * count + diversity)]:
            shuffled = np.empty((repeats, len(q)))
            for category in np.unique(code):
                group = np.flatnonzero(code == category)
                shuffled[:, group] = rng.permuted(
                    np.broadcast_to(value[group], (repeats, len(group))), axis=1
                )
            np.testing.assert_allclose(shuffled.sum(axis=1), value.sum())
            for name, z in logits.items():
                net, gain = measure(y[q], z, shuffled)
                a, b = truth[name]
                row[name][label] = {
                    "bins": len(np.unique(code)),
                    "mean_net": round(float(net.mean()), 3),
                    "mean_log_gain": round(float(gain.mean()), 3),
                    "net_ge_real": int((net >= a).sum()),
                    "ll_ge_real": int((gain >= b - 1e-10).sum()),
                }
        report[part] = row
    return report


def main():
    ids, g, y, _, refs, views = data()
    n = len(y)
    scopes, controls, arms = signals(ids, g)
    pieces = {}
    for part, ref in refs.items():
        pieces[part] = []
        for i in range(5):
            tag = f"{part}{i}"
            t, q = get_rows(tag)
            np.testing.assert_array_equal(views[tag][0], q)
            assert not np.intersect1d(g[t], g[q]).size
            pieces[part].append(q)
        np.testing.assert_array_equal(
            np.sort(np.concatenate(pieces[part])), np.flatnonzero(np.isfinite(ref[:n]))
        )
    base = refs["fold"][n:]
    old = base >= 0.5
    past = list(archive(ids[n:]).values())
    seen = np.zeros(len(old), bool)
    files = sorted((ART / "local_d14/shortlist").glob("*.csv"))
    assert len(files) >= 10
    for path in files:
        table = pd.read_csv(path)
        np.testing.assert_array_equal(ids[n:], table.PassengerId)
        prior = table.Transported.to_numpy()
        if int(path.name[:2]) <= 10:
            seen |= old != prior
        past.append(prior)

    def check(d):
        pred = odds(base) + d[n:] >= 0
        row = {
            "changed": int((old != pred).sum()),
            "new": int(((old != pred) & ~seen).sum()),
            "duplicate": any(np.array_equal(pred, h) for h in past),
        }
        for k, p in refs.items():
            q = np.flatnonzero(np.isfinite(p[:n]) & scopes["all"][:n])
            row[k] = compare(y, p, d, q)
            row[k]["by_fold"] = [compare(y, p, d, q)["net"] for q in pieces[k]]
        return row

    def passes(row):
        return (
            row["new"]
            and not row["duplicate"]
            and all(row[k]["net"] > 0 and row[k]["log_gain"] > 0 for k in refs)
        )

    results = {name: check(a["12"]) for name, a in arms.items()}
    keep = [name for name, v in results.items() if passes(v)]
    report = {
        "reference": "59789584",
        "method": "F observed positive spend. Same-family diversity, names = scope_power_logitMultiplier. Pair 12 uses FoodCourt and ShoppingMall vs other three. Adaptively explored 33 variants plus controls. All validation labels reused, including in the 4-fold proxy ensemble.",
        "services": FEES,
        "coverage": {
            k: [
                int((z[:n] & np.isfinite(refs["fold"][:n])).sum()),
                int(z[:n].sum()),
                int(z[n:].sum()),
            ]
            for k, z in scopes.items()
        },
        "existing_changes_F": int((seen & scopes["all"][n:]).sum()),
        "controls": {k: check(d) for k, d in controls.items()},
        "results": results,
        "screened": keep,
        "shams": {},
        "saved": [],
    }
    OUT.mkdir(exist_ok=True)
    if keep:
        refs["fresh"], pieces["fresh"] = replication_partition(ids, g, n)
    for key in keep:
        arm = arms[key]
        result = check(arm["12"])
        results[key] = result
        other = {pair: check(d) for pair, d in arm.items() if pair != "12"}
        report["shams"][key] = other
        higher = {k: sum(v[k]["log_gain"] >= result[k]["log_gain"] for v in other.values()) for k in refs}
        result["shams_equal_or_better_ll"] = higher
        print(key, result)
        if passes(result) and max(higher.values()) < 5:
            d = arm["12"]
            result["changed_ids"] = ids[n:][(odds(base) + d[n:] >= 0) != old].tolist()
            result["incremental"], bills = overlap(ids, y, refs, d)
            if key == "Earth_1_1.5":
                report["calibration_check"] = calibration_check(y, refs, bills, scopes["Earth"], controls, d)
                for part in refs:
                    row = report["calibration_check"][part]
                    for name, expected in [
                        ("reference", result[part]),
                        ("01", result["incremental"]["01"][part]),
                    ]:
                        assert all(expected[k] == v for k, v in row[name]["real"].items())
            shifts = {k: np.where(np.isfinite(p[:n]), d[:n], np.nan) for k, p in refs.items()}
            path = OUT / f"{key}.npz"
            packet = {"ids": ids[n:], "delta": d[n:], **shifts}
            if path.exists():
                with np.load(path) as previous:
                    for column, values in packet.items():
                        np.testing.assert_array_equal(previous[column], values)
            else:
                np.savez_compressed(path, **packet)
            report["saved"].append(key)
    report["peak_mib"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024),
        1,
    )
    print(report["coverage"], report["saved"], report["peak_mib"])
    (OUT / "summary.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
