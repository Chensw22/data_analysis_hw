"""Simultaneously reconcile comparable passengers' scores under signed basket dominance."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from experiments.booking_party_matching_d06.export_secondary import features
from experiments.catboost_single_missing_d03.run import FEES
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.matched_partner_outcome_d06.run import nuisance
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_partner_incumbent import load

ART = ROOT / "artifacts/basket_dominance_projection_d06"
REPORT = ROOT / "reports" / ART.name
DONOR = ART.parent / "matched_partner_outcome_d06"
ARMS = ("query", "sign_control", "training", "shuffled_training")
WEIGHT = (0.5, 0.5, 0.25, 0.25)


def geometry(raw, groups):
    fees = raw[FEES].to_numpy(float)
    valid = (
        np.isfinite(fees).all(1)
        & (fees > 0).any(1)
        & raw.CryoSleep.eq("False").to_numpy()
        & raw[["HomePlanet", "Destination", "Deck", "Side"]]
        .ne("?")
        .all(axis=1)
        .to_numpy()
    )
    age = raw.Age.to_numpy(float)
    cabin = raw.CabinNumber.to_numpy(float)
    ix = np.flatnonzero(valid & np.isfinite(age) & np.isfinite(cabin))
    keys = raw.iloc[ix][["HomePlanet", "Destination", "Deck", "Side"]].assign(
        multi=raw.BookingSize.iloc[ix] > 1
    )
    edges = [[], []]
    for chunk in keys.groupby(list(keys.columns), sort=False).indices.values():
        rows = ix[chunk]
        a, b = np.triu_indices(len(rows), k=1)
        low, high = rows[a], rows[b]
        ok = (
            (groups[low] != groups[high])
            & (abs(age[low] - age[high]) <= 8)
            & (abs(cabin[low] - cabin[high]) <= 180)
        )
        low, high = low[ok], high[ok]
        d = fees[high] - fees[low]
        for out, sign in zip(
            edges, ([-1, 1, 1, -1, -1], [1, -1, -1, 1, -1]), strict=True
        ):
            diff = d * sign
            up = (diff >= 0).all(1) & (diff > 0).any(1)
            down = (diff <= 0).all(1) & (diff < 0).any(1)
            out.extend((np.c_[low[up], high[up]], np.c_[high[down], low[down]]))
    return [np.vstack(e) for e in edges]


def project(p, edges):
    before = np.asarray(p, float)
    a, b = edges.T
    size = len(before)
    if not len(edges):
        return before.copy(), dict(edges=0, affected=0)
    delta = before[a] - before[b]

    def divergence(dual):
        return np.bincount(a, dual, minlength=size) - np.bincount(
            b, dual, minlength=size
        )

    def objective(dual):
        v = divergence(dual)
        return 0.5 * (v @ v) - dual @ delta, v[a] - v[b] - delta

    opt = minimize(
        objective,
        np.zeros(len(a)),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * len(a),
        options=dict(maxiter=1800, ftol=1e-15, gtol=2e-8),
    )
    assert opt.success, opt.message
    distance = divergence(opt.x)
    adjusted = before - distance
    residual = adjusted[a] - adjusted[b]
    gap = abs(opt.x @ residual)
    violation = max(0.0, float(residual.max()))
    assert violation < 8e-6 and gap < 2e-4 and abs(distance.sum()) < 1e-9
    isolated = np.ones(size, bool)
    isolated[edges.ravel()] = False
    np.testing.assert_array_equal(adjusted[isolated], before[isolated])
    assert np.all((adjusted > 0) & (adjusted < 1))
    return adjusted, dict(
        edges=len(edges),
        covered=int((~isolated).sum()),
        affected=int((abs(distance) > 1e-6).sum()),
        violation=violation,
        gap=gap,
        iterations=int(opt.nit),
    )


def predict(tag, data):
    frame, y, g, ids, home, paid, edges, parents = data
    t, q = get_rows(tag)
    assert not np.intersect1d(g[t], g[q]).size
    path = ART / (tag + ".npz")
    spec = sha256(REPORT / "protocol.json")
    base = parents[int(tag.startswith("alt"))][q]
    if not path.exists():
        old, new = [], []
        audits = []

        def subset(rows, e):
            index = np.full(len(ids), -1)
            index[rows] = np.arange(len(rows))
            edge = index[e]
            return edge[(edge >= 0).all(1)]

        for e in edges:
            projected, audit = project(base, subset(q, e))
            old.append(base)
            new.append(projected)
            audits.append(audit)
        rows = np.r_[t, q]
        if tag == "full":
            ordinary = nuisance(frame, y, g, t, q)[rows]
        else:
            with np.load(DONOR / (tag + ".npz")) as z:
                for k, v in (("t", t), ("q", q), ("labels", y[t]), ("ids", ids[q])):
                    np.testing.assert_array_equal(z[k], v)
                ordinary = z["p"]
        joint = subset(rows, edges[0])
        unconditioned, audit = project(ordinary, joint)
        audits.append(audit)
        rng = np.random.default_rng(290513)
        strata = (
            10 * home[t]
            + 5 * paid[t]
            + np.minimum(4, (ordinary[: len(t)] * 5).astype(int))
        )
        shuffled = y[t].copy()
        for c in np.unique(strata):
            sel = strata == c
            shuffled[sel] = rng.permutation(shuffled[sel])
        for labels in (y[t], shuffled):
            anchored = ordinary.copy()
            anchored[: len(t)] = 0.75 * ordinary[: len(t)] + 0.25 * labels
            projected, audit = project(anchored, joint)
            old.append(unconditioned[len(t) :])
            new.append(projected[len(t) :])
            audits.append(audit)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            t=t,
            q=q,
            ids=ids[q],
            labels=y[t],
            old=old,
            new=new,
            base=base,
            spec=spec,
            audits=json.dumps(audits),
        )
        tmp.replace(path)
    with np.load(path) as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("base", base),
            ("spec", spec),
        ):
            np.testing.assert_array_equal(z[k], v)
        old, new, audits = z["old"], z["new"], json.loads(z["audits"].item())
    moved = np.stack(
        [replay(base, a, b, w, 1e-7) for a, b, w in zip(old, new, WEIGHT, strict=True)]
    )
    return q, base, moved, old, new, audits, sha256(path)


def main():
    x, extra, y, g, ids = features()
    edges = geometry(x, g)
    _, home = np.unique(x.HomePlanet, return_inverse=True)
    paid = (x[FEES].to_numpy() > 0).any(1)
    full_ids, labels, baseline, known, later = load()
    _, _, alternate, all_rows, _ = load(alternate=True)
    np.testing.assert_array_equal(ids, full_ids)
    np.testing.assert_array_equal(y, labels)
    data = (
        pd.concat([x, extra], axis=1),
        y,
        g,
        ids,
        home,
        paid,
        edges,
        (baseline, alternate),
    )
    r = dict(
        reference="59446939",
        spec=sha256(REPORT / "protocol.json"),
        edges=[len(s) for s in edges],
    )
    test, base_test, test_moved, before, after, r["full_audit"], r["full"] = predict(
        "full", data
    )
    r["test_changes"] = ((test_moved >= 0.5) != (base_test >= 0.5)).sum(1).tolist()
    print("full", r["edges"], r["test_changes"], flush=True)
    for prefix, scope in (("fold", known), ("alt", all_rows)):
        r[prefix] = {"folds": {}}
        batches = []
        for k in (4, 0, 1, 2, 3):
            tag = prefix + str(k)
            q, base, moved, _, _, audits, digest = predict(tag, data)
            net = [comparison(y[q], base, p)["net"] for p in moved]
            pair_truth = []
            for e in edges:
                a, b = e[np.isin(e, q).all(1)].T
                pair_truth.append(
                    dict(
                        ordered=int((y[a] < y[b]).sum()),
                        reversed=int((y[a] > y[b]).sum()),
                    )
                )
            r[prefix]["folds"][tag] = dict(
                packet=digest, net=net, audits=audits, outcome_order=pair_truth
            )
            print(tag, net, flush=True)
            batches.append((q, base, moved))
        q, base, moved = (
            np.concatenate(v, axis=-1) for v in zip(*batches, strict=True)
        )
        np.testing.assert_array_equal(np.sort(q), np.flatnonzero(scope))
        for name, sel in (("overall", np.ones(len(q), bool)), ("later", later[q])):
            r[prefix][name] = {
                arm: comparison(y[q[sel]], base[sel], p[sel])
                for arm, p in zip(ARMS, moved, strict=True)
            }
    r["eligible"] = []
    for i in (0, 2):
        arm = ARMS[i]
        h, v = [r[k]["overall"][arm]["net"] for k in ("fold", "alt")]
        beats = any(
            r[k]["overall"][arm]["net"] > r[k]["overall"][ARMS[i + 1]]["net"]
            for k in ("fold", "alt")
        )
        if (
            min(h, v) >= 0
            and h + v > 0
            and beats
            and r["fold"]["later"][arm]["net"] >= 0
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
            test_moved[i],
            r,
            version="rank_first_basket_dominance_" + arm,
            weight=WEIGHT[i],
        )
    (REPORT / "results.json").write_text(json.dumps(r, indent=2) + "\n")
    print("eligible", r["eligible"], flush=True)


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
