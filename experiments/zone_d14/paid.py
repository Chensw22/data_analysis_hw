"""Test one-sided adjustments for paying passengers on E/G and A-D.

The subgroup, direction and weight were selected on historical panels.
Rebuild all routed predictions on the four-fold split for a separate check.
"""

import json
from shutil import copyfile
import pandas as pd
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.zone_d14.regional import cluster, WEIGHTS, CACHED, load_manifest, routed_predictions
from experiments.zone_d14.run import data, graph, score, FEES
from experiments.zone_d14.random_effect import integrated
from experiments.zone_d14.assess import paired
from experiments.local_d14.shortlist import archive
from online_iteration_d11 import freeze
from experiments.local_d14.evaluate import ART, ROOT, REPORT, SEEDS, compare, odds, sha256

OUT = ART / "replication_d14"


def fresh():
    assert sha256(WEIGHTS) == "b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2"
    x, y, g, ids = load_manifest()
    n = len(y)
    base, global_p, routed = np.full((3, n), np.nan)
    parts = []
    for k in range(4):
        with np.load(OUT / f"fold{k}.npz") as z:
            q, t = z["q"], z["t"]
            np.testing.assert_array_equal(ids[q], z["ids"])
            assert np.isnan(base[q]).all() and not np.intersect1d(g[t], g[q]).size
            base[q] = expit(odds(z["pred"]).mean(0))
            global_p[q] = z["pred"][3]
        routed[q] = expit(cluster(x, g, t, q, k, out=OUT))
        parts.append(q)
        print("routed", k, len(q), flush=True)
    assert np.isfinite([base, global_p, routed]).all()
    return base, global_p, routed, parts


def masks(ids):
    x, _, _, roster = load_manifest()
    np.testing.assert_array_equal(ids, roster)
    deck = x.Deck
    amount = x[FEES].fillna(0).to_numpy()
    retail = amount[:, 1:3].sum(1)
    personal = amount[:, [0, 3, 4]].sum(1)
    up = deck.isin(["E", "G"]).to_numpy(bool) & (retail + personal > 0)
    down = deck.isin(list("ABCD")).to_numpy(bool) & (retail > personal)
    assert not np.any(up & down)
    return up, down


def adjustments(base, regional, scope):
    up, down = (v[: len(base)] for v in scope)
    gap = odds(regional) - odds(base)
    increase = 0.75 * np.maximum(0, gap) * up
    decrease = np.minimum(0, gap) * down
    return dict(
        up=increase,
        down=decrease,
        paid=increase + decrease,
        opposite=0.75 * np.minimum(0, gap) * up + np.maximum(0, gap) * down,
        both_directions=gap * (0.75 * up + down),
        unshrunk=np.maximum(0, gap) * up + decrease,
    )


def member_check(ids, y, p, scope):
    """Use the same fitted contexts with one or eight ensemble members."""
    n = len(y)
    light, eight = np.full((2, len(ids)), np.nan)
    for tag in [f"fold{i}" for i in range(5)] + ["full"]:
        for c in range(6):
            path = f"{tag}_cluster{c}.npz"
            with np.load(CACHED / path) as a, np.load(ART / "causilo_eight_context_members_d03" / path) as z:
                q = a["query"]
                assert z["source_sha256"].item() == sha256(CACHED / path)
                np.testing.assert_array_equal(z["q"], q)
                np.testing.assert_array_equal(z["ids"], ids[q])
                eight[q] = z["p"]
                if tag != "full":
                    with np.load(ART / "causilo_cluster_context_d02" / path) as v:
                        np.testing.assert_array_equal(v["selected"], a["train"])
                        np.testing.assert_array_equal(v["ask"], q)
                        light[q] = v["p"]
    keep = np.flatnonzero(np.isfinite(p[:n]))
    result = {}
    for label, forecasts in [("one", light), ("eight", eight)]:
        np.testing.assert_array_equal(np.flatnonzero(np.isfinite(forecasts[:n])), keep)
        result[label] = {}
        updates = adjustments(p, forecasts, scope)
        for name in ("up", "down", "paid"):
            v = updates[name]
            r = compare(y, p, v, keep)
            if label == "eight":
                assert np.isfinite(v[n:]).all()
                r["changes"] = int(np.sum((odds(p[n:]) + v[n:] >= 0) != (p[n:] >= 0.5)))
            result[label][name] = r
    return result


def controls(s, scope):
    ids, g, y, _, bases, _ = s
    n = len(y)
    routed = routed_predictions(s)
    changes = {}
    for key, p in bases.items():
        for name, v in adjustments(p, routed[key], scope).items():
            changes.setdefault(name, {})[key] = v
    zone = ART / "zone_d14/joint_party.npz"
    party = graph(ids, g, 0.5)[2]["party"]
    assert not np.any(party & (scope[0] | scope[1]))
    with np.load(zone) as z:
        np.testing.assert_array_equal(z["ids"], ids[n:])
        shift = dict(fold=np.r_[z["fold"], z["delta"]], alt=np.r_[z["alt"], np.full(4277, np.nan)])
    for k, p in bases.items():
        shift[k] += 0.25 * party * (odds(routed[k]) - odds(p))
    with np.load(ART / "proposal_d14_regional/prediction_packet.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids[n:])
        np.testing.assert_allclose(shift["fold"][n:], odds(z["new"]), rtol=0, atol=1e-10)
    stats = {}
    for name, d in changes.items():
        row, _ = score(s, d)
        for k, p in bases.items():
            row["orders_" + k] = paired(g, y, p, d[k][:n])
            if name not in ("up", "down", "paid"):
                continue
            refits = []
            for seed in SEEDS:
                with np.load(ART / f"local_d14/cal_{seed}.npz") as z:
                    np.testing.assert_array_equal(z["ids"], ids[:n])
                    ref = expit(odds(p[:n]) + z["ref_" + k])
                v = adjustments(ref, routed[k][:n], scope)[name]
                refits.append(compare(y, ref, v, np.flatnonzero(np.isfinite(ref)))["net"])
            row["reassign_" + k] = refits
        stats[name] = row
        print(
            name, row["fold"], row["alt"], row["changes"], row.get("reassign_fold"), row.get("reassign_alt")
        )
    return changes, shift, stats


def replicate(s, scope):
    ids, g, y, _, _, _ = s
    p, ordinary, regional, folds = fresh()
    a = adjustments(p, regional, scope)
    fields, eligible, gates = graph(ids, g, 0.5)
    (x, prior), pop = fields["shared_field"]
    zone = np.zeros(len(y))
    for k, q in enumerate(folds):
        with np.load(OUT / f"fold{k}.npz") as z:
            t = z["t"]
        b = q[gates["party"][q]]
        target = integrated(x, prior, g, t[pop[t]], b, y, eligible, False)
        zone[b] = 0.75 * target + 0.25 * odds(regional[b]) - odds(p[b])

    def stats(d):
        row = compare(y, p, d, np.arange(len(y)))
        row["fold_net"] = [compare(y, p, d, q)["net"] for q in folds]
        assert sum(row["fold_net"]) == row["net"]
        row["orders"] = paired(g, y, p, d)
        return row

    old = stats(zone)
    prev = json.loads((REPORT / "regional.json").read_text())["replication"]["paired"]
    for key in ["fixed", "harmed", "net", "fold_net"]:
        assert old[key] == prev[key]
    # Retrospective diagnostic only. A reference already using local forecasts
    # leaves a smaller gap for the identical one-sided rule to close.
    sensitivity = []
    for weight in (0, 0.2, 0.4, 0.6, 0.8):
        ref = expit((1 - weight) * odds(p) + weight * odds(regional))
        d = adjustments(ref, regional, scope)
        sensitivity.append(
            dict(
                regional_logit_weight=weight,
                baseline_correct=int(((ref >= 0.5) == y).sum()),
                **{k: compare(y, ref, d[k], np.arange(len(y))) for k in ("up", "down", "paid")},
            )
        )
    ordinary_control = {k: stats(d) for k, d in adjustments(p, ordinary, scope).items()}
    return a, zone, stats, ordinary_control, sensitivity


def run():
    s = data()
    ids, g, y, _, bases, _ = s
    n = len(y)
    scope = masks(ids)
    changes, shift, hist = controls(s, scope)
    a, zone, stats, ordinary, sensitivity = replicate(s, scope)
    check = {k: stats(d) for k, d in a.items()}
    report = dict(
        reference="59789584",
        scope="Paid on E/G: only raise, using 75% of regional Causilo log-odds gap. On A-D with FoodCourt plus ShoppingMall above the other three fees: only lower, using full gap. Missing charges counted as zero.",
        selection="Scopes and directions explored on reused panels and ordinary Causilo. Four-fold routed Causilo refitted after selecting the two scopes. Controls are opposite direction, unrestricted and unshrunk. No automatic queue change.",
        eligible=[
            dict(
                covered=int(np.sum(z[:n] & np.isfinite(bases["fold"][:n]))),
                train=int(z[:n].sum()),
                test=int(z[n:].sum()),
            )
            for z in scope
        ],
        historical=hist,
        global_control=ordinary,
        baseline_check="Post hoc sensitivity only. Blend the four-fold reference with regional forecasts in log odds before applying the same rule. These are not estimates of the incumbent weights.",
        baseline_sensitivity=sensitivity,
        members=member_check(ids, y, bases["fold"], scope),
        replication=check,
    )
    print("replication", check, flush=True)

    # Keep the paired rule only if both component directions transfer.
    def valid(k):
        return (
            check[k]["net"] > 0
            and check[k]["log_gain"] > 0
            and all(
                hist[k][p][0] > hist[k][p][1]
                and hist[k][p][2] > 0
                and hist[k]["orders_" + p]["net_without_best"] > 0
                for p in bases
            )
        )

    selected = "paid" if valid("up") and valid("down") and valid("paid") else "up" if valid("up") else None
    report["selected"] = selected
    if selected:
        both = {k: d + shift[k] for k, d in changes[selected].items()}
        assert not np.any(zone * a[selected])
        hist["with_07"] = score(s, both)[0]
        check["with_07"] = stats(zone + a[selected])
        print("selected", selected, hist["with_07"], check["with_07"])
        report["candidates"] = release(s, report, changes[selected], both)
    (REPORT / "paid.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def release(s, detail, paid, combined):
    ids, _, y, _, bases, _ = s
    n = len(y)
    parent = bases["fold"][n:]
    prior = archive(ids[n:])
    other = np.zeros(len(parent), bool)
    files = sorted((ART / "local_d14/shortlist").glob("0[1-8]_*.csv"))
    assert len(files) == 8
    for csv in files:
        table = pd.read_csv(csv)
        np.testing.assert_array_equal(table.PassengerId, ids[n:])
        labels = table.Transported.to_numpy()
        prior[sha256(csv)] = labels
        other |= labels != (parent >= 0.5)
    results = []
    selected = detail["selected"]
    for number, name, k, d in [(9, "paid", selected, paid), (10, "paid_regional", "with_07", combined)]:
        r = detail["historical"][k]
        check = detail["replication"][k]
        assert check["net"] > 0 and check["log_gain"] > 0
        assert all(r[v][0] > r[v][1] and r[v][2] > 0 for v in bases)
        delta = d["fold"][n:]
        decision = odds(parent) + delta >= 0
        assert r["changes"] == int(np.sum(decision != (parent >= 0.5)))
        assert not any(np.array_equal(decision, v) for v in prior.values())
        method = "On E/G with positive spend, take 75% of upward regional Causilo log-odds gaps."
        if selected == "paid":
            method += " On A-D where FoodCourt and ShoppingMall together exceed other recorded charges, take all downward gaps."
        paths = [CACHED / f"full_cluster{i}.npz" for i in range(6)]
        if k == "with_07":
            paths.append(ART / "zone_d14/joint_party.npz")
            method += " Also use 07 on its disjoint unbilled population."
        evidence = dict(
            reference="59789584",
            exploratory=True,
            method=method,
            details="reports/local_d14/paid.json",
            sources={str(p.relative_to(ROOT)): sha256(p) for p in paths},
            validation=dict(historical=r, partition_20261214=check),
        )
        packet = dict(
            parent=parent,
            ids=ids[n:],
            old=np.full(len(parent), 0.5),
            new=expit(delta),
            recipe="increment",
            weight=1.0,
        )
        proposal = freeze(name, packet, evidence, batch="d14")
        path = ART / proposal / "submission.csv"
        table = pd.read_csv(path)
        np.testing.assert_array_equal(table.PassengerId, ids[n:])
        np.testing.assert_array_equal(table.Transported, decision)
        target = ART / f"local_d14/shortlist/{number:02d}_{name}.csv"
        copyfile(path, target)
        assert sha256(path) == sha256(target)
        prior[sha256(path)] = decision
        results.append(
            dict(
                proposal=proposal,
                sha256=sha256(path),
                file=str(target.relative_to(ROOT)),
                new_vs_first_eight=int(np.sum((decision != (parent >= 0.5)) & ~other)),
            )
        )
    return results


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
