"""Condition an exact assignment posterior on observed training passengers."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.booking_party_matching_d06.export_secondary import features
from experiments.booking_party_matching_d06.pairs import manifest
from experiments.catboost_single_missing_d03.run import FEES
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.latent_assignment_outcomes_d06.law import fit, setup
from experiments.matched_partner_outcome_d06.run import nuisance
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_partner_incumbent import load

ART = ROOT / "artifacts/latent_assignment_outcomes_d06"
REPORT = ROOT / "reports" / ART.name
DONOR = ART.parent / "matched_partner_outcome_d06"
MARGINALS = ART.parent / "booking_soft_partner_d06/marginals.npz"
ARMS = ("conditioning", "sham_conditioning", "integrated", "sham_integrated")


def generate(tag, data):
    table, y, g, ids, paid, home, geo, _ = data
    _, _, prior, _, uniform, own, edge, x = geo
    t, q = get_rows(tag)
    assert not np.intersect1d(g[t], g[q]).size
    rows = np.r_[t, q]
    if tag == "full":
        base = nuisance(table, y, g, t, q)
    else:
        with np.load(DONOR / (tag + ".npz")) as z:
            for k, v in (("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t])):
                np.testing.assert_array_equal(z[k], v)
            base = np.full(len(ids), np.nan)
            base[rows] = z["p"]
    assert np.all((base[rows] > 0) & (base[rows] < 1))
    train = np.zeros(len(ids), bool)
    train[t] = True
    labels = np.full(len(ids), -1)
    labels[t] = y[t]
    odds = logit(base)
    beta, post, trace, update = fit(geo, train, odds, labels)
    perm = labels.copy()
    rng = np.random.default_rng(8119)
    strata = home[t] * 10 + paid[t] * 5 + np.minimum(4, (base[t] * 5).astype(int))
    for k in np.unique(strata):
        b = t[strata == k]
        perm[b] = rng.permutation(labels[b])
    test_edges = np.isin(own, q)
    obs_edges = train[own]
    sham, _ = update(beta, perm[own[obs_edges]])
    passenger, slot = own[test_edges], edge[test_edges]
    candidate = expit(odds[passenger] + x[test_edges] @ beta)
    result = []
    for weights in (post, sham, prior, uniform):
        total = np.bincount(passenger, weights=weights[slot], minlength=len(ids))[q]
        p = np.bincount(
            passenger, weights=weights[slot] * candidate, minlength=len(ids)
        )[q]
        have = total > 0
        np.testing.assert_allclose(total[have], 1.0, atol=1e-10)
        p[~have] = base[q[~have]]
        result.append(p)
    single = np.bincount(passenger, minlength=len(ids))[q] <= 1
    np.testing.assert_allclose(
        np.asarray(result)[:, single], np.tile(base[q[single]], (4, 1)), atol=1e-12
    )
    path = ART / (tag + ".npz")
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        q=q,
        t=t,
        ids=ids[q],
        labels=y[t],
        p=result,
        coef=beta,
        trace=trace,
        spec=sha256(REPORT / "protocol.json"),
        prior=sha256(MARGINALS),
    )
    tmp.replace(path)


def forecast(tag, data):
    _, y, _, ids, *_, parents = data
    t, q = get_rows(tag)
    path = ART / (tag + ".npz")
    if not path.exists():
        generate(tag, data)
    with np.load(path) as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("spec", sha256(REPORT / "protocol.json")),
            ("prior", sha256(MARGINALS)),
        ):
            np.testing.assert_array_equal(z[k], v)
        post, sham, prior, uniform = z["p"]
        trace = z["trace"].tolist()
    before = np.stack([prior, prior, uniform, uniform])
    after = np.stack([post, sham, post, sham])
    base = parents[int(tag.startswith("alt"))][q]
    return (
        q,
        base,
        replay(base, before, after, 0.25, 1e-7),
        before,
        after,
        trace,
        sha256(path),
    )


def main():
    raw, extra, y, g, ids = features()
    full, left, right, groups, order = manifest(ROOT)
    np.testing.assert_array_equal(groups, g)
    np.testing.assert_array_equal(order, ids)
    paid = (raw[FEES].to_numpy() > 0).any(1).astype(float)
    sleep = (raw.CryoSleep.to_numpy() == "True").astype(float)
    _, home = np.unique(raw.HomePlanet, return_inverse=True)
    geo = setup(full, left, right, g, paid, sleep, MARGINALS)
    parent_ids, labels, parent, known, later = load()
    _, _, alt, all_rows, _ = load(alternate=True)
    np.testing.assert_array_equal(ids, parent_ids)
    np.testing.assert_array_equal(y, labels)
    data = pd.concat([raw, extra], axis=1), y, g, ids, paid, home, geo, (parent, alt)
    r = {
        "reference": "59446939",
        "spec": sha256(REPORT / "protocol.json"),
        "prior": sha256(MARGINALS),
    }
    test, base_test, moved_test, before, after, r["full_trace"], r["full"] = forecast(
        "full", data
    )
    r["test_changes"] = ((moved_test >= 0.5) != (base_test >= 0.5)).sum(1).tolist()
    print("full", r["test_changes"], r["full_trace"], flush=True)
    for prefix, scope in (("fold", known), ("alt", all_rows)):
        batches = []
        r[prefix] = {"folds": {}}
        for k in (4, 0, 1, 2, 3):
            tag = prefix + str(k)
            q, base, moved, old, new, trace, digest = forecast(tag, data)
            batches.append((q, base, moved, old, new))
            net = [comparison(y[q], base, a)["net"] for a in moved]
            r[prefix]["folds"][tag] = dict(trace=trace, net=net, packet=digest)
            print(tag, net, flush=True)
        q, base, moved, old, new = (
            np.concatenate(v, axis=-1) for v in zip(*batches, strict=True)
        )
        np.testing.assert_array_equal(np.sort(q), np.flatnonzero(scope))
        for name, sel in (("overall", np.ones(len(q), bool)), ("later", later[q])):
            r[prefix][name] = {
                arm: dict(
                    native=comparison(y[q[sel]], old[i, sel], new[i, sel]),
                    transfer=comparison(y[q[sel]], base[sel], moved[i, sel]),
                )
                for i, arm in enumerate(ARMS)
            }
        (REPORT / (prefix + ".json")).write_text(json.dumps(r[prefix], indent=2) + "\n")
    r["eligible"] = []
    for i in (0, 2):
        arm = ARMS[i]
        h, v = [r[s]["overall"][arm]["transfer"]["net"] for s in ("fold", "alt")]
        control = any(
            r[s]["overall"][arm]["transfer"]["net"]
            > r[s]["overall"][ARMS[i + 1]]["transfer"]["net"]
            for s in ("fold", "alt")
        )
        if (
            min(h, v) >= 0
            and h + v > 0
            and control
            and r["fold"]["later"][arm]["transfer"]["net"] >= 0
            and r["test_changes"][i]
        ):
            r["eligible"].append(arm)
    for arm in r["eligible"]:
        i = ARMS.index(arm)
        freeze(
            ids[test],
            base_test,
            before[i],
            after[i],
            moved_test[i],
            r,
            version="rank_first_latent_assignment_" + arm,
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(r, indent=2) + "\n")
    print("eligible", r["eligible"], flush=True)


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
