"""Separate participation bias from paired accuracy gains in historical replays."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.local_d14.evaluate import ART, REPORT, ROOT, compare, odds, get_rows
from experiments.bills_d14.run import study, table, combine
from experiments.lightpfn_d02.run import load_manifest
from experiments.zone_d14.run import data, graph, FEES
from experiments.zone_d14.random_effect import integrated


def complete_panels(ids, g, y, refs, shifts):
    """Recover two full grouped reference series and the four-fold corrections."""
    n = len(y)
    base, causal, context, bills = np.full((4, n), np.nan)
    zone = np.zeros(n)
    models, eligible, gates = graph(ids, g, 0.5)
    (x, prior), pop = models["shared_field"]
    for k in range(4):
        with np.load(ART / f"replication_d14/fold{k}.npz") as z:
            t, q = z["t"], z["q"]
            np.testing.assert_array_equal(z["ids"], ids[q])
            assert not np.intersect1d(g[t], g[q]).size and np.isnan(base[q]).all()
            base[q] = expit(odds(z["pred"]).mean(0))
            bills[q] = z["bills"]
        b = q[gates["party"][q]]
        zone[b] = 0.75 * (integrated(x, prior, g, t[pop[t]], b, y, eligible, False) - odds(base[b]))
    # The single Causilo fits share training orders with the five-fold
    # replays. Re-run the corrections including all formerly missing queries.
    manifest, labels, orders, check = load_manifest()
    for a, b in ((ids, check), (g, orders), (y, labels)):
        np.testing.assert_array_equal(a, b)
    feature = table(ids)
    pay = manifest[FEES].sum(axis=1).to_numpy() > 0
    bill_gates = dict(pay=pay, zero=~pay, earth=manifest.HomePlanet.eq("Earth").fillna(False).to_numpy(bool))
    full_bills = np.full(n, np.nan)
    zone_logits = np.zeros(n)
    for k in range(5):
        with np.load(ART / f"independent_booking_partition_d05/fold{k}_context_reference.npz") as z:
            t, q = z["t"], z["q"]
            np.testing.assert_array_equal(z["ids"], ids[q])
            np.testing.assert_array_equal(z["labels"], y[t])
            assert np.isin(z["support"], t).all()
            np.testing.assert_array_equal(z["support_labels"], y[z["support"]])
            assert not np.intersect1d(g[t], g[q]).size and np.isnan(context[q]).all()
            a, b = get_rows(f"alt{k}")
            np.testing.assert_array_equal(t, a)
            np.testing.assert_array_equal(q, b)
            context[q] = z["causal"]
        with np.load(ART / f"causilo_full_d02/fold{k}.npz") as z:
            q = pd.Index(ids).get_indexer(z["ids"])
            assert q.min() >= 0 and not np.intersect1d(g[z["train"]], g[q]).size
            dev = q < n
            assert np.isnan(causal[q[dev]]).all()
            causal[q[dev]] = z["p"][dev]
            t, covered = get_rows(f"fold{k}")
            np.testing.assert_array_equal(z["train"], t)
            q = q[dev]
            np.testing.assert_array_equal(np.sort(q[np.isfinite(refs["fold"][q])]), np.sort(covered))
        _, arms = study((t, q), feature, (ids, g, y, bill_gates))
        arms = combine(arms)
        full_bills[q] = 0.6 * (arms["censor_pay"] + arms["retail_both"])
        b = q[gates["party"][q]]
        zone_logits[b] = integrated(x, prior, g, t[pop[t]], b, y, eligible, False)
    with np.load(ART / "causilo_full_d02/aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(z["causilo_full"][:n], causal)
    assert np.isfinite([base, bills, zone, causal, context, full_bills, zone_logits]).all()
    party = gates["party"][:n]
    known = np.isfinite(refs["fold"])
    match = 0.75 * (zone_logits - odds(refs["fold"])) * party
    np.testing.assert_allclose(shifts["fold"]["zone"][known], match[known], rtol=0, atol=1e-10)
    np.testing.assert_allclose(shifts["fold"]["bills"][known], full_bills[known], rtol=0, atol=1e-10)
    # On the alternate folds only the comparator changes.
    alt = shifts["alt"]
    shifts.update(
        context=dict(
            bills=alt["bills"], zone=alt["zone"] + 0.75 * (odds(refs["alt"]) - odds(context)) * party
        ),
        causilo_full=dict(bills=full_bills, zone=0.75 * (zone_logits - odds(causal)) * party),
        fresh=dict(bills=bills, zone=zone),
    )
    refs.update(causilo_full=causal, context=context, fresh=base)


def sensitivity(ids, g, y, bases):
    n = len(y)
    valid = np.isfinite(bases["fold"][:n])
    refs = dict(fold=bases["fold"][:n], alt=bases["alt"][:n])
    shifts = {}
    for key in ("fold", "alt"):

        def read(path):
            with np.load(ART / (path + ".npz")) as z:
                np.testing.assert_array_equal(z["ids"], ids[n:])
                np.testing.assert_array_equal(np.isfinite(z[key]), np.isfinite(refs[key]))
                return z[key]

        shifts[key] = dict(
            bills=read("bills_d14/censor_pay") + read("bills_d14/retail_both"),
            zone=read("zone_d14/joint_party"),
        )
    complete_panels(ids, g, y, refs, shifts)
    for pair in shifts.values():
        assert np.nansum(np.abs(pair["bills"] * pair["zone"])) == 0
        pair["both"] = pair["bills"] + pair["zone"]
    affected = np.isin(g[:n], g[:n][~valid])
    result = {}
    for name, mask in dict(
        covered=valid,
        omitted=~valid,
        affected_orders=affected,
        unaffected_orders=~affected,
        all=np.ones(n, bool),
    ).items():
        q = np.flatnonzero(mask)
        item = dict(rows=len(q), orders=len(np.unique(g[q])), correct={}, net={})
        for key, p in refs.items():
            if not np.isfinite(p[q]).all():
                continue
            item["correct"][key] = int(((p[q] >= 0.5) == y[q]).sum())
            item["net"][key] = {k: compare(y, p, v, q)["net"] for k, v in shifts[key].items()}
        result[name] = item
    for key, total in result["all"]["net"].items():
        for a, b in [("covered", "omitted"), ("affected_orders", "unaffected_orders")]:
            assert all(v == result[a]["net"][key][k] + result[b]["net"][key][k] for k, v in total.items())
    return result


def legacy(ids, g, y, known):
    """Recompute both amendment gates before consulting any additional votes."""
    from certified_tree_release_n25 import structural_inputs
    from grouped_peer_release_replay_n25 import limits
    from exaone_veto_audit_n26 import branches
    from full_roster_booking_validation_n23 import data as original

    raw, labels, _, f = original()
    n = len(y)
    test = pd.read_csv(ROOT / "data/raw/test.csv", usecols=raw.columns.tolist())
    roster = pd.concat([raw, test], ignore_index=True)
    np.testing.assert_array_equal(roster.PassengerId, ids)
    np.testing.assert_array_equal(y, labels)
    patch, peer, sleep, party = structural_inputs(roster)
    cache = ART / "nov26_patched_cabins"
    with np.load(cache / "known_0_1_2_3_4_5_6_7.npz") as z:
        np.testing.assert_array_equal(z["fold"], f)
        prior = z["prior"]
    np.testing.assert_array_equal(known, prior >= 0)
    with np.load(ART / "nov25_production_anchor_cpu/oof.npz") as z:
        np.testing.assert_array_equal(z["passenger"], ids[:n])
        np.testing.assert_array_equal(z["fold"], f)
        w, family = z["witness"], z["family"]
    directory = ART / "coverage_d14"
    lower, raise_it = np.zeros((2, n), bool)
    voters = dict(exaone=ART / "nov26_grouped_exaone_veto", v44=directory / "v44")
    vetoes = {name: np.zeros(n, bool) for name in voters}
    for k in range(8):
        t, q = np.flatnonzero(f != k), np.flatnonzero(f == k)
        assert not np.intersect1d(g[t], g[q]).size
        with (
            np.load(cache / f"fold{k}.npz") as z,
            np.load(ART / f"nov25_grouped_peer_teacher/release{k}.npz") as a,
        ):
            for key, v in dict(t=t, q=q, train_y=y[t], native=a["native"], patch_ids=q[patch[q]]).items():
                np.testing.assert_array_equal(z[key], v)
            np.testing.assert_array_equal(a["ids"], ids[q])
            np.testing.assert_array_equal(a["q"], q)
            repaired = z["native"]
            repaired[patch[q]] = z["patch_p"]
            p, cert, base = limits(
                repaired, np.zeros(len(q), bool), peer[q], a["shift"], sleep[q], w[q], party[q], family[q]
            )
            np.testing.assert_array_equal(p[~patch[q]], a["p108"][~patch[q]])
            np.testing.assert_array_equal(prior[q], np.where(cert, base, -1))
            assert not np.any(patch[q] & ~cert)
        for name, folder in voters.items():
            with np.load(folder / f"fold{k}.npz") as z:
                for key, v in dict(t=t, q=q, training_labels=y[t]).items():
                    np.testing.assert_array_equal(z[key], v)
                vote = z["p"]
            assert ((0 <= vote) & (vote <= 1)).all() and vote.shape == q.shape
            lower[q], raise_it[q], no_down, no_up = branches(
                p, sleep[q] & (w[q] < 0.5), party[q] & (family[q] >= 0.60), vote
            )
            vetoes[name][q] = no_down | no_up
    np.testing.assert_array_equal(lower | raise_it, ~known)
    denied = np.logical_or.reduce(list(vetoes.values()))
    assert not np.any(known & denied)
    prior[denied] = lower[denied]
    np.savez_compressed(directory / "prior.npz", ids=ids[:n], fold=f, prior=prior)
    focus = (raw.HomePlanet.eq("Earth") & raw.Cabin.str[0].eq("G") & ~raw[FEES].gt(0).any(axis=1)).to_numpy(
        bool
    )
    return dict(
        omitted_earth_G_unbilled=int((~known & focus).sum()),
        omitted_solo=int((~known & (np.bincount(g)[g[:n]] == 1)).sum()),
        possible_lower=int(lower.sum()),
        possible_raise=int(raise_it.sum()),
        vetoes={name: int(v.sum()) for name, v in vetoes.items()},
        vetoed_lower=int((denied & lower).sum()),
        vetoed_raise=int((denied & raise_it).sum()),
        remaining_v131=int((prior < 0).sum()),
        remaining_current=int((~known).sum()),
    )


def main():
    ids, g, y, _, bases, _ = data()
    panels = sensitivity(ids, g, y, bases)
    print(panels, flush=True)
    upstream = legacy(ids, g, y, np.isfinite(bases["fold"][: len(y)]))
    print(upstream)
    report = dict(
        reference=59789584,
        scope="Historical development only. Coverage mask from v131. EXAONE and v44 retrained on those eight folds resolve upstream signs only. Current replay coverage is unchanged.",
        units="Net correct passengers relative to each panel's own reference. Orders containing any omitted row are counted in full.",
        references=dict(
            fold="59789584 historical replay",
            alt="Alternate partition using a different ensemble",
            fresh="Four-fold ensemble with new training orders",
            causilo_full="Causilo alone using the primary order split",
            context="Regionally routed Causilo alone using the alternate order split",
        ),
        upstream=upstream,
        panels=panels,
    )
    (REPORT / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
