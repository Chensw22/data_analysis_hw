"""Conditional itinerary comparisons among unbilled Earth booking companions."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.earth_d14.worker import FEES, load_manifest, split
from experiments.fmixed_d14.run import inner_teacher
from experiments.local_d14.complete import CACHE, stats
from experiments.local_d14.evaluate import ART, REPORT, odds, compare
from experiments.local_d14.small_charges import export
from experiments.roster_cells_d14.worker import profiles
from experiments.solo_zones_d14.affinity import inputs
from experiments.zone_d14.assess import paired
from scored_neighborhood_incumbent import proxy, adjustments


def training(x, y, g):
    design = np.c_[inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)]
    for key, count in (("fresh", 4), ("alt", 5), ("fold", 5), ("full", 1)):
        for k in range(count):
            tag = key + str(k) if key != "full" else key
            t, q = split(tag)
            assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
            yield key, t, q, inner_teacher(design, g, y, t)


def itinerary_features(x, g):
    pool = profiles(x, g)[0] == 4
    tr = x.Destination.eq("TRAPPIST-1e").to_numpy(bool, na_value=False)
    other = ~tr & x.Destination.notna().to_numpy()

    def count(m):
        return np.bincount(g, weights=m)[g]

    size = count(pool)
    peers = count(pool & other)
    i = pool & tr & (peers > 0)
    j = pool & other & (count(pool & tr) > 0)
    left = pd.DataFrame(dict(booking=g[i], left=np.flatnonzero(i)))
    right = pd.DataFrame(dict(booking=g[j], right=np.flatnonzero(j)))
    pairs = left.merge(right, on="booking")
    assert not x.loc[pool, FEES].gt(0).any(axis=None)
    features = {
        "route_count": i * peers,
        "any": i.astype(float),
        "larger": i * (size >= 3),
        "root": i * np.sqrt(peers),
        "triples": pool * tr * (size >= 3),
        "all_larger": pool * (size >= 3),
        "two": pool * (size == 2),
        "excess": pool * np.maximum(size - 2, 0) / 3,
        "size_trend": pool * (size > 1) * (3 - size),
    }
    return i, j, size, features, pairs


def predict(x, y, g, design):
    i, j, size, features, pairs = design
    records = {}
    for key, t, q, p in training(x, y, g):
        scores = records.setdefault(key, {})
        # In discordant pairs, condition on exactly one transported passenger.
        # No outcomes from held-out orders enter this contrast.
        use = np.isin(pairs.left, t)
        a = pairs.left.to_numpy()[use]
        b = pairs.right.to_numpy()[use]
        assert np.isin(b, t).all()
        discordant = y[a] != y[b]
        a, b = a[discordant], b[discordant]
        base = expit(odds(p[a]) - odds(p[b]))
        wt = 1 / np.bincount(g[a])[g[a]]
        coefficient = wt @ (y[a] - base) / (8 + wt @ (base * (1 - base)))
        effects = dict(pair=coefficient * i[q], pair_split=coefficient * (0.5 * i[q] - 0.5 * j[q]))
        # Estimate the marginal residual on the same nested training forecasts.
        for name, field in features.items():
            z = field[t].astype(float)

            def step(w):
                return (w * z) @ (y[t] - p[t]) / (8 + np.sum(w * z * z * p[t] * (1 - p[t])))

            effects[name] = step(1) * field[q]
            if name == "route_count":
                effects["equal_orders"] = step(1 / np.maximum(size[t], 1)) * field[q]
                effects["root_orders"] = step(1 / np.sqrt(np.maximum(size[t], 1))) * field[q]
                effects["withhold_six"] = step(size[t] != 6) * field[q]
        for name, v in effects.items():
            curve = scores.setdefault(name, np.full(len(g), np.nan))
            assert np.isnan(curve[q]).all() and np.isfinite(v).all()
            curve[q] = v
    return records


def run():
    x, y, g, ids = load_manifest()
    n = len(y)
    with np.load(CACHE / "peer_sleep.npz") as z:
        for k, v in dict(y=y, ids=ids, group=g).items():
            np.testing.assert_array_equal(z[k], v)
        mixed = z["chosen"]
        aligned = z["aligned"]
    with np.load(ART / "local_d14/reference.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        old = z["primary"]
    ii, labels, prior, known, _ = proxy(True)
    np.testing.assert_array_equal(ii, ids)
    np.testing.assert_array_equal(labels, y)
    alt = expit(odds(prior) + adjustments(ids, prior, True))
    np.testing.assert_array_equal(np.isfinite(alt[:n]), known)
    design = itinerary_features(x, g)
    i, j, size, features, _ = design
    forecasts = predict(x, y, g, design)
    report = dict(
        description="Unbilled Earth passengers going to TRAPPIST with at least one other unbilled Earth passenger going elsewhere on their booking. Exclude unknown destinations from both roles. Route_count is the number of such other passengers. Fit one ridge Newton step with penalty 8 on inner CatBoost probabilities. Pair variants condition on one positive per discordant pair and weight each booking once.",
        limits="Exploratory comparison on repeatedly used labels. Inspect sensitivity to bookings with six unbilled travelers after observing their large residuals. Withhold_six omits these examples from estimation of the coefficient only. Historical scores have a separate legacy calibration dependency.",
        target=int(i[:n].sum()),
        comparison=int(j[:n].sum()),
        target_bookings=len(np.unique(g[:n][i[:n]])),
        test_target=int(i[n:].sum()),
        screen={},
        values=["net", "log_gain"],
        results={},
        by_size={},
    )
    for name in forecasts["full"]:
        full = forecasts["full"][name][n:]
        f = forecasts["fresh"][name][:n]
        a = forecasts["alt"][name][:n]
        historical = forecasts["fold"][name][:n]
        refs = dict(
            mixed=(mixed, (f + a) / 2), aligned=(aligned, f), legacy=(old, historical), alternate=(alt, a)
        )
        row = {}
        for key, (p, d) in refs.items():
            valid = np.isfinite(p[:n])
            np.testing.assert_array_equal(np.isfinite(d), valid)
            stat = compare(y, p, d, np.flatnonzero(valid))
            row[key] = [stat["net"], stat["log_gain"]]
            if name == "route_count":
                stat["orders"] = paired(g, y, p[:n], d)
                stat["test_delta"] = (
                    int(((odds(p[n:]) + full >= 0) != (p[n:] >= 0.5)).sum()) if key != "alternate" else None
                )
                report["results"][key] = stat
        report["screen"][name] = row
        print(name, list(row.values()))
    d = (forecasts["fresh"]["route_count"] + forecasts["alt"]["route_count"]) / 2
    d[n:] = forecasts["full"]["route_count"][n:]
    strict = forecasts["fresh"]["route_count"].copy()
    strict[n:] = d[n:]
    chosen = expit(odds(mixed) + d)
    other = expit(odds(aligned) + strict)
    np.testing.assert_array_equal(chosen[n:] >= 0.5, other[n:] >= 0.5)
    for name, p, base in (("mixed", chosen, mixed), ("aligned", other, aligned)):
        report["results"][name].update(stats(y, g, base, p))
    for k in range(2, 8):
        r = np.flatnonzero(i[:n] & (size[:n] == k))
        report["by_size"][k] = dict(rows=len(r), bookings=len(np.unique(g[r])), **compare(y, mixed, d, r))
    report["results"]["excluding_six"] = compare(y, mixed, d, np.flatnonzero(size[:n] != 6))
    report["test"] = export("itinerary", ids[n:], chosen[n:], old[n:] >= 0.5)
    report["combined_with_peer_sleep"] = {}
    with np.load(CACHE / "charges_sleep.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        for k, out, prior in (("mixed", chosen, z["chosen"]), ("aligned", other, z["aligned"])):
            delta = odds(out[:n]) - odds(prior[:n])
            row = stats(y, g, prior, out)
            row["orders"] = paired(g, y, prior[:n], delta)
            report["combined_with_peer_sleep"][k] = row
    route_test = features["route_count"][n:]
    coefficient = d[n:][i[n:]] / route_test[i[n:]]
    np.testing.assert_allclose(coefficient, coefficient[0], atol=1e-12, rtol=0)
    report["full_coefficient"] = float(coefficient[0])
    online = old[n:] >= 0.5
    plan = np.zeros(len(online), bool)
    for file in (ART / "local_d14/shortlist").glob("*.csv"):
        candidate = pd.read_csv(file)
        np.testing.assert_array_equal(candidate.PassengerId, ids[n:])
        plan |= candidate.Transported.to_numpy() != online
    change = (odds(old[n:]) + d[n:] >= 0) != online
    report["incumbent_only"] = dict(
        test_changes=int(change.sum()), outside_original_shortlist=int(np.sum(change & ~plan))
    )
    print(report["combined_with_peer_sleep"], report["incumbent_only"])
    np.savez_compressed(CACHE / "itinerary.npz", ids=ids, y=y, group=g, chosen=chosen, aligned=other)
    (REPORT / "itinerary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
