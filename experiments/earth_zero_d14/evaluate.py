"""Whole-booking comparisons for the zero-charge Earth cohort."""

import json
import numpy as np
import pandas as pd
from scipy.special import betaln, expit, softmax
from threadpoolctl import threadpool_limits

from experiments.earth_zero_d14.worker import OUT, SEED, WEIGHT, NAMES, design, split, load_manifest
from experiments.local_d14.complete import CACHE
from experiments.local_d14.evaluate import ART, REPORT, odds, compare
from experiments.zone_d14.assess import paired

MODELS = NAMES + ["pool", "average"]


def bins(x, roles):
    # Integrate over all subsets of seven coarse manifest attributes.
    def cat(v):
        return pd.factorize(v, use_na_sentinel=False)[0]

    return [
        cat(x.Destination),
        cat(x.CryoSleep),
        cat(x.Age < 13),
        cat(x.BookingSize == 1),
        cat(roles.paid_peers > 0),
        cat(x.Deck.eq("G")),
        cat(roles.unknown_charges > 0),
    ]


def partition(tag, g, y, t, q, fields):
    with np.load(ART / f"pulse_d14/feature_{tag}.npz") as z:
        a, b = split(tag)
        for name, values in dict(t=a, q=b, labels=y[a]).items():
            np.testing.assert_array_equal(z[name], values)
        for k in range(3):
            f = z["folds"] == k
            assert f.any() and not np.intersect1d(g[a[f]], g[a[~f]]).size
        score = z["score"][np.r_[t, q]]
    assert np.isfinite(score).all()
    # No starboard reading, low, moderate or strong exposure. The width
    # and center for training passengers exclude their entire booking.
    location = np.digitize(score, [1e-10, 0.2, 0.65])
    _, order, count = np.unique(g[t], return_inverse=True, return_counts=True)
    w = 1 / count[order]
    yes = w * y[t]
    no = w - yes
    evidence, pred = [], []
    for mask in range(1 << len(fields)):
        code = location
        for j, v in enumerate(fields):
            if mask & (1 << j):
                code = code * (1 + v.max()) + v[np.r_[t, q]]
        _, index = np.unique(code, return_inverse=True)
        train = index[: len(t)]
        ask = index[len(t) :]
        h = np.bincount(train, weights=yes, minlength=index.max() + 1) + 2.5
        m = np.bincount(train, weights=no, minlength=index.max() + 1) + 1.5
        evidence.append(np.sum(betaln(h, m) - betaln(2.5, 1.5)))
        pred.append((h / (h + m))[ask])
    return softmax(evidence) @ np.stack(pred)


def collect(tag, active, fields, y, g, ids):
    t, q = split(tag)
    assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
    t, q = t[active[t]], q[active[q]]
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in dict(
            ids=ids[q], t=t, q=q, labels=y[t], weights=WEIGHT, seed=SEED, names=NAMES, fields=[8, 22, 22]
        ).items():
            np.testing.assert_array_equal(z[k], v)
        p = z["p"]
    pool = partition(tag, g, y, t, q, fields)
    data = np.vstack([p, pool, p.mean(0)])
    assert data.shape == (len(MODELS), len(q)) and np.all((data > 0) & (data < 1))
    return q, data


def forecasts(fields, active, y, g, ids):
    n = len(y)
    panels = {}
    for key, count in [("fresh", 4), ("alt", 5), ("fold", 5), ("test", 1)]:
        size = n if key != "test" else len(ids) - n
        bank = np.full((len(MODELS), size), np.nan)
        seen = np.zeros(size, bool)
        for i in range(count):
            tag = "full" if key == "test" else key + str(i)
            q, p = collect(tag, active, fields, y, g, ids)
            index = q if key != "test" else q - n
            assert not seen[index].any()
            bank[:, index] = p
            seen[index] = True
        if key != "fold":
            np.testing.assert_array_equal(seen, active[n:] if key == "test" else active[:n])
        panels[key] = bank
    panels["mean"] = (panels["fresh"] + panels["alt"]) / 2
    return panels


def measures(g, y, base, pred, scopes):
    result = {}
    for name, v in zip(MODELS, pred, strict=True):
        result[name] = {}
        for scope, use in scopes.items():
            q = use & np.isfinite(base) & np.isfinite(v)
            row = {}
            for weight in (0.5, 1.0):
                shift = np.where(q, weight * (odds(v) - odds(base)), 0.0)
                stat = compare(y, base, shift, np.flatnonzero(q))
                if scope == "all":
                    stat["orders"] = paired(g, y, base, np.where(np.isfinite(base), shift, np.nan))
                row["half" if weight == 0.5 else "direct"] = stat
            result[name][scope] = row
    return result


def run():
    x, y, g, ids = load_manifest()
    n = len(y)
    active, views = design(x, g, ids)
    panels = forecasts(bins(x, views[1]), active, y, g, ids)
    with np.load(CACHE / "predictions.npz") as z:
        for k, v in dict(ids=ids, group=g, y=y).items():
            np.testing.assert_array_equal(z[k], v)
        base = z["control_paid_pool"]
        common = z["common_wrong"]
        np.testing.assert_array_equal(z["cell"] == 4, active)
    solo = x.BookingSize.eq(1).to_numpy()
    port = x.Side.eq("P").fillna(False).to_numpy(bool)
    scopes = dict(all=active[:n], solo=solo[:n], party=~solo[:n], port=port[:n], other_side=~port[:n])
    assert ((base[:n] >= 0.5) == y).sum() == 7263
    print("rows", int(active[:n].sum()), int(active[n:].sum()))
    report = dict(
        design="First three views fit on identical training orders. Compact keeps deck, side, cabin number, destination, age, booking size, sleep, and missing fee count. Roles adds 14 within-booking covariates. Starboard erases port numbers from roles. Average uses their mean probabilities.",
        pool="Power likelihood over 128 subsets of seven observed attributes with Beta(2.5,1.5) cell priors and total weight one per active order. All 128 partitions include four levels of the separately cross-fitted deck exposure. No posterior weight fitting on held outcomes.",
        scope="Development only. The Earth/no-positive-bill route includes imputed origins. Compare separately on the original booking partitions, and their fixed mean. Full refit common to both. The historical masked replay is secondary.",
        base_correct=7263,
        active=int(active[:n].sum()),
        test_active=int(active[n:].sum()),
        results={},
        test={},
    )
    for key in ("fresh", "alt", "mean"):
        row = measures(g, y, base[:n], panels[key], scopes)
        report["results"][key] = row
        for name, v in zip(MODELS, panels[key], strict=True):
            stats = row[name]["all"]
            for kind, w in (("half", 0.5), ("direct", 1.0)):
                pred = odds(base[:n]) + np.nan_to_num(w * (odds(v) - odds(base[:n])))
                stats[kind]["correct"] = int(((pred >= 0) == y).sum())
                assert stats[kind]["correct"] == report["base_correct"] + stats[kind]["net"]
        print(
            key,
            {
                name: [(v["half"]["net"], v["direct"]["net"]) for v in list(r.values())[:3]]
                for name, r in row.items()
            },
        )
    print(
        "likelihoods",
        [(name, r["all"]["half"]["log_gain"], r["all"]["direct"]["log_gain"]) for name, r in row.items()],
    )
    for name, v in zip(MODELS, panels["test"], strict=True):
        test = base[n:]
        report["test"][name] = {}
        for key, weight in [("half", 0.5), ("direct", 1.0)]:
            p = expit(odds(test) + np.where(active[n:], weight * (odds(v) - odds(test)), 0.0))
            report["test"][name][key] = int(((p >= 0.5) != (test >= 0.5)).sum())
    with np.load(ART / "local_d14/reference.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        old = z["primary"]
    historical = measures(g, y, old[:n], panels["fold"], scopes)
    report["results"]["historical"] = historical
    print(
        "historical",
        {name: [r["all"][k]["net"] for k in ("half", "direct")] for name, r in historical.items()},
    )
    applicable = active[:n] & common
    prior = (base[:n] >= 0.5) == y
    report["previous_common"] = int(applicable.sum())
    report["new_coverage"] = {}
    for key in ("fresh", "alt", "mean"):
        votes = panels[key] >= 0.5
        right = votes == y[None, :]
        ensemble = right[:3]
        report["new_coverage"][key] = dict(
            any_of_three_fixed=int((applicable & ensemble.any(0)).sum()),
            all_three_fixed=int((applicable & ensemble.all(0)).sum()),
            all_three_harmed=int((active[:n] & prior & ~ensemble.any(0)).sum()),
            any_fixed=int((applicable & right.any(0)).sum()),
            unanimous_fixed=int((applicable & right.all(0)).sum()),
            unanimous_harmed=int((active[:n] & prior & ~right.any(0)).sum()),
        )
    report["decision"] = (
        "Keep the incumbent. In neither full-coverage partition did any direct or half-strength change increase the number correct across all 1777 active rows."
    )
    print(report["new_coverage"])
    (REPORT / "earth_zero.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
