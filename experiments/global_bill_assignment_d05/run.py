"""Estimate the likelihood of a named receipt allocation conditional on its unordered charges."""

from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp, softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lookahead_boost_d05.coverage import remaining_forests
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_booking_conformity

FEES = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
ARMS = ("independent", "sequential", "global")
OUT = ART / "global_bill_assignment_d05"
REPORT = ROOT / "reports" / OUT.name


def table(ids):
    fields = ["PassengerId", "Cabin", "HomePlanet", "Destination", "Age", "CryoSleep", "VIP", *FEES]
    f = pd.concat(
        [pd.read_csv(ROOT / f"data/official/{s}.csv", usecols=fields) for s in ("train", "test")],
        ignore_index=True,
    )
    np.testing.assert_array_equal(f.PassengerId, ids)
    room = f.Cabin.str.split("/", expand=True)
    group = f.PassengerId.str[:4]
    bills = f[FEES].to_numpy(float)
    active = bills > 0
    size = active.sum(1)
    unique = np.array([len(np.unique(r[r > 0])) for r in bills])
    eligible = np.isfinite(bills).all(1) & (size >= 2) & (unique == size)
    ordered = np.log1p(np.sort(np.nan_to_num(bills), axis=1))
    total = ordered[:, -1]
    cat = pd.get_dummies(
        pd.DataFrame(
            dict(
                home=f.HomePlanet,
                dest=f.Destination,
                deck=room[0],
                side=room[2],
                sleep=f.CryoSleep,
                vip=f.VIP,
            )
        )
        .astype("string")
        .fillna("?"),
        dtype=float,
    )
    numeric = np.c_[
        f.Age.fillna(28) / 40, (total - 6) / 2, (size - 3) / 2, group.map(group.value_counts()) / 4
    ]
    context = np.c_[np.ones(len(f)), cat.to_numpy(), numeric]
    prior = np.c_[context, active, np.isnan(bills), ordered, pd.to_numeric(room[1]).fillna(-1), f.Age.isna()]
    return context, prior, bills, eligible, group.to_numpy()


def blocks(rows, bills, ctx):
    keys = (bills[rows] > 0) @ (1 << np.arange(5))
    result = []
    for key in np.unique(keys):
        at = np.flatnonzero(keys == key)
        ix = rows[at]
        service = np.flatnonzero(bills[ix[0]] > 0)
        values = bills[np.ix_(ix, service)]
        m = len(service)
        ranks = np.argsort(np.argsort(values, axis=1), axis=1)
        log = np.log1p(values)
        phi = np.stack([(log - log.mean(1, keepdims=True)) / 2, 2 * ranks / (m - 1) - 1], axis=-1)
        perms = np.asarray(list(permutations(range(m))))
        # For local largest-charge-first normalization, only as-yet unassigned services compete.
        allowed = values[:, :, None] <= values[:, None, :]
        result.append((at, service, ctx[ix], phi, phi[:, perms, :], allowed))
    return result


def evaluate(w, parts, mode, grad=False):
    n = sum(len(p[0]) for p in parts)
    losses = np.empty(n)
    jac = np.zeros_like(w)
    for at, service, ctx, phi, assignments, allowed in parts:
        util = np.einsum("nc,csd->nsd", ctx, w[:, service, :], optimize=True)
        observed = np.sum(util * phi, axis=(1, 2))
        if mode == "global":
            energy = np.einsum("nsd,npsd->np", util, assignments, optimize=True)
            losses[at] = logsumexp(energy, axis=1) - observed
            if grad:
                expected = np.einsum("np,npsd->nsd", softmax(energy, axis=1), assignments, optimize=True)
        else:
            energy = util @ phi.transpose(0, 2, 1)
            if mode == "sequential":
                energy = np.where(allowed, energy, -np.inf)
            losses[at] = logsumexp(energy, axis=1).sum(1) - observed
            if grad:
                expected = softmax(energy, axis=1) @ phi
        if grad:
            jac[:, service, :] += np.einsum("nc,nsd->csd", ctx, expected - phi, optimize=True)
    return losses, jac


def check():
    fees = np.array([[3.0, 9.0, 0.0, 5.0, 0.0], [13.0, 1.0, 0.0, 7.0, 0.0]])
    ctx = np.array([[1.0, -0.3], [1.0, 0.7]])
    p = blocks(np.arange(2), fees, ctx)
    w = np.random.default_rng(441).normal(size=(2, 5, 2)) / 3
    for arm in ARMS:
        losses, gradient = evaluate(w, p, arm, True)
        assert np.all(losses >= 0)
        num = []
        for unit in np.eye(w.size):
            delta = 1e-5 * unit.reshape(w.shape)
            above = evaluate(w + delta, p, arm)[0].sum()
            below = evaluate(w - delta, p, arm)[0].sum()
            num.append((above - below) / 2e-5)
        np.testing.assert_allclose(num, gradient.ravel(), atol=1e-7)
        # Sum the joint probabilities over all six allocations of the first invoice.
        all_fees = np.repeat(fees[:1], 6, axis=0)
        all_fees[:, [0, 1, 3]] = list(permutations(fees[0, [0, 1, 3]]))
        pp = blocks(np.arange(6), all_fees, np.repeat(ctx[:1], 6, axis=0))
        mass = np.exp(-evaluate(w, pp, arm)[0]).sum()
        if arm == "independent":
            assert 0 < mass < 1
        else:
            np.testing.assert_allclose(mass, 1, atol=1e-12)


def forecast(tag, ids, y, t, q, payload):
    context, x, bills, eligible, groups = payload
    assert not set(groups[t]).intersection(groups[q])
    t = t[eligible[t]]
    ask = q[eligible[q]]
    path = OUT / f"{tag}.npz"
    if not path.exists():
        prior = (
            HistGradientBoostingClassifier(
                max_iter=180,
                max_leaf_nodes=15,
                learning_rate=0.055,
                l2_regularization=4,
                min_samples_leaf=25,
                early_stopping=False,
                random_state=441,
            )
            .fit(x[t], y[t])
            .predict_proba(x[ask])[:, 1]
        )
        queries = blocks(ask, bills, context)
        class_loss = []
        shape = (context.shape[1], 5, 2)
        for label in (0, 1):
            training = blocks(t[y[t] == label], bills, context)
            results = []
            for mode in ARMS:

                def loss(flat):
                    w = flat.reshape(shape)
                    v, j = evaluate(w, training, mode, True)
                    return v.sum() + 4 * (flat @ flat), j.ravel() + 8 * flat

                sol = minimize(
                    loss,
                    np.zeros(np.prod(shape)),
                    jac=True,
                    method="L-BFGS-B",
                    options={"maxiter": 220, "ftol": 1e-11},
                )
                assert sol.success, sol.message
                results.append(evaluate(sol.x.reshape(shape), queries, mode)[0])
            class_loss.append(results)
        add = np.asarray(class_loss[0]) - np.asarray(class_loss[1])
        vals = np.vstack([prior, expit(logit(prior)[None, :] + add)])
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, q=q, ids=ids[ask], train=ids[t], labels=y[t], pred=vals)
        tmp.replace(path)
    with np.load(path) as z:
        for key, v in (("q", q), ("ids", ids[ask]), ("train", ids[t]), ("labels", y[t])):
            np.testing.assert_array_equal(z[key], v)
        assert z["pred"].shape == (4, len(ask)) and np.isfinite(z["pred"]).all()
        p = np.full((4, len(q)), 0.5)
        p[:, eligible[q]] = z["pred"]
    return p


def main():
    check()
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    ids, y, best, known, later = load_booking_conformity()
    _, held, vote, unresolved = remaining_forests()
    np.testing.assert_array_equal(ids[: len(y)][known], held)
    payload = table(ids)
    eligible = payload[3]
    n = len(y)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        fold, res = z["folds"][0, :n], z["reserved"][:n]
    report = dict(
        reference=59376537,
        folds={},
        eligible_test=int(eligible[n:].sum()),
        method="Condition on complete receipts with at least two distinct positive charges and no ties. Fit a separate assignment likelihood in each outcome class, preserving the active service names and the unordered multiset of charges. All arms share utilities for centered log charge and relative rank varying with registration, counts and maximum charge. Compare a globally normalized one-to-one assignment, a descending-charge sequential choice without replacement, and independent service choices with replacement. Add each likelihood ratio to the same assignment-blind tree prior and transfer one quarter of global versus sequential log odds to the scored parent.",
        gate="Require positive five-fold transfer against both incumbent and independent-choice transfer, improved native accuracy against sequential choice, and nonnegative late net or three improving folds.",
    )
    oof = np.full((5, n), np.nan)
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        t = np.arange(n) if k == "full" else np.flatnonzero(~res & (fold != k))
        q = np.arange(n, len(ids)) if k == "full" else np.flatnonzero(known & (fold == k))
        prior, ind, seq, glob = forecast(tag, ids, y, t, q, payload)
        score = replay(best[q], seq, glob, 0.25, 1e-7)
        ctrl = replay(best[q], seq, ind, 0.25, 1e-7)
        if k == "full":
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            report["changed_test"] = int(((score >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(
                ids[q],
                best[q],
                seq,
                glob,
                score,
                report,
                version="rank_first_global_bill_assignment",
                weight=0.25,
            )
            return
        oof[:, q] = [score, ctrl, seq, glob, prior]
        report["folds"][k] = comparison(y[q], best[q], score)
        if k == 3:
            np.testing.assert_array_equal(known, np.isfinite(oof[0]))
            m = known & eligible[:n]
            report["all"] = comparison(y[known], best[:n][known], oof[0, known])
            report["independent_control"] = comparison(y[known], oof[1, known], oof[0, known])
            report["native_sequential"] = comparison(y[m], oof[2, m], oof[3, m])
            report["native_blind"] = comparison(y[m], oof[4, m], oof[3, m])
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            ix = eligible[:n][known] & unresolved
            wrong = vote != y[known]
            only = ((oof[3, known] >= 0.5) != vote) & ((oof[2, known] >= 0.5) == vote)
            report["unresolved"] = dict(
                rows=int((ix & wrong).sum()),
                unique_fix=int((ix & wrong & only).sum()),
                unique_harm=int((ix & ~wrong & only).sum()),
            )
            gains = [report[s]["net"] for s in ("all", "independent_control", "native_sequential")]
            ok = min(gains) > 0 and (
                report["later"]["net"] >= 0 or sum(r["net"] > 0 for r in report["folds"].values()) >= 3
            )
            report["status"] = "eligible" if ok else "retired"
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(report["status"], gains, report["later"]["net"], flush=True)
            if not ok:
                return


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
