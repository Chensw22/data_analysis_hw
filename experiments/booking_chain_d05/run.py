"""Propagate passenger-level evidence through exact booking outcome distributions."""

from pathlib import Path
import json
import sys

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from scipy.special import expit, logit, logsumexp, softmax

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from exaone_validation_data import CATEGORICAL
from experiments.bart_receipt_slope_d04.run import data
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_exception_d05.evaluate import FEES
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "booking_chain_d05"
REPORT = ROOT / "reports" / OUT.name


def order_blocks(x, groups, size, rows):
    fee = x[FEES].sum(axis=1, min_count=1).fillna(-1).to_numpy()
    age = x.Age.fillna(np.inf).to_numpy()
    order = rows[np.lexsort((rows, fee[rows], age[rows], groups[rows]))]
    blocks = {}
    for n in range(2, int(size.max()) + 1):
        block = order[size[order] == n].reshape(-1, n)
        assert np.all(groups[block] == groups[block[:, :1]])
        if len(block):
            blocks[n] = block
    return blocks


def attributes(x, members, paid):
    age = x.Age.fillna(-1).to_numpy()[members]
    fees = np.log1p(x[FEES].sum(axis=1).to_numpy()[members])
    return dict(
        BookingSize=np.full(len(members), members.shape[1]),
        BookingPayers=paid[members].sum(1),
        BookingMeanLogSpend=fees.mean(1),
        BookingMeanObservedAge=np.divide(np.maximum(0, age).sum(1), np.maximum(1, (age >= 0).sum(1))),
    )


def make_rows(x, members, pos, reverse, paid, static, paid_true, other_true):
    # For inference each row has all possible predecessor assignments; training uses the realized one.
    repeat = paid_true.shape[1]
    payer_count = paid[members[:, :pos]].sum(1)
    base = x.iloc[np.repeat(members[:, pos], repeat)].reset_index(drop=True)
    for key, values in static.items():
        base[key] = np.repeat(values, repeat)
    base["Reverse"] = int(reverse)
    base["PrecedingPayers"] = np.repeat(payer_count, repeat)
    base["PrecedingOthers"] = pos - base["PrecedingPayers"]
    base["TransportedPayers"] = paid_true.ravel()
    base["TransportedOthers"] = other_true.ravel()
    return base


def train_model(x, paid, blocks, y, context):
    tables, targets = [], []
    for members in blocks.values():
        static = attributes(x, members, paid)
        for rev in (False, True):
            m = members[:, ::-1] if rev else members
            for pos in range(m.shape[1]):
                pre = m[:, :pos]
                a = (context[pre] * paid[pre]).sum(1)[:, None]
                b = (context[pre] * (~paid[pre])).sum(1)[:, None]
                tables.append(make_rows(x, m, pos, rev, paid, static, a, b))
                targets.append(y[m[:, pos]])
    table = pd.concat(tables, ignore_index=True)
    target = np.concatenate(targets)
    model = CatBoostClassifier(
        iterations=450,
        depth=5,
        learning_rate=0.04,
        l2_leaf_reg=5,
        random_seed=441,
        thread_count=2,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(table, target, cat_features=CATEGORICAL, sample_weight=np.full(len(target), 0.5))
    return model


def state_bits(n):
    return (np.arange(1 << n)[:, None] >> np.arange(n)) & 1


def joint(model, x, members, paid):
    n = members.shape[1]
    states = state_bits(n)
    index = np.arange(len(states))
    static = attributes(x, members, paid)
    paths = []
    for rev in (False, True):
        m = members[:, ::-1] if rev else members
        logs = np.zeros((len(m), len(states)))
        for pos in range(n):
            prefix = state_bits(pos)
            previous = paid[m[:, :pos]]
            a = previous.astype(int) @ prefix.T
            b = (~previous).astype(int) @ prefix.T
            tab = make_rows(x, m, pos, rev, paid, static, a, b)
            p = (
                model.predict_proba(tab, thread_count=2)[:, 1]
                .reshape(len(m), len(prefix))
                .clip(1e-9, 1 - 1e-9)
            )
            chosen = p[:, index % len(prefix)]
            logs += np.where(states[None, :, pos], np.log(chosen), np.log1p(-chosen))
        # Express both chain distributions in the forward passenger coordinates.
        if rev:
            logs = logs[:, states[:, ::-1] @ (1 << np.arange(n))]
        np.testing.assert_allclose(logsumexp(logs, axis=1), 0, atol=1e-12)
        paths.append(logs)
    return np.logaddexp(*paths) - np.log(2), states


def cavity(log_joint, states, external):
    marginal = np.exp(log_joint) @ states
    base = logit(marginal.clip(1e-9, 1 - 1e-9))
    evidence = np.where(np.isfinite(external), logit(external.clip(1e-9, 1 - 1e-9)) - base, 0)
    with_peers = softmax(log_joint + evidence @ states.T, axis=1) @ states
    # In a binary model a passenger's own log-likelihood ratio adds exactly to their log odds.
    return marginal, expit(logit(with_peers.clip(1e-14, 1 - 1e-14)) - evidence)


def forecast(tag, x, groups, size, paid, ids, y, reference, t, q):
    path = OUT / f"{tag}.npz"
    if path.exists():
        with np.load(path) as z:
            for key, arr in (
                ("ids", ids[q]),
                ("q", q),
                ("train", ids[t]),
                ("labels", y[t]),
                ("reference", reference[q]),
            ):
                np.testing.assert_array_equal(z[key], arr)
            return z["old"], z["new"], z["joint_loss"], z["complete_bookings"].item(), z["active"]
    assert not np.intersect1d(groups[t], groups[q]).size
    train = order_blocks(x, groups, size, t)
    # Held fold masks omit a few members. Include their manifest records and integrate their unknown outcomes.
    ask = np.flatnonzero(np.isin(groups, groups[q]))
    query = order_blocks(x, groups, size, ask)
    evidence = np.full(len(ids), np.nan)
    evidence[q] = reference[q]
    contexts = [y, y.copy()]
    rng = np.random.default_rng(441)
    bins = pd.DataFrame(
        dict(
            paid=paid[t],
            sleep=x.CryoSleep.iloc[t].to_numpy(),
            age=np.digitize(x.Age.fillna(-1).to_numpy()[t], [0, 13, 20, 35, 55]),
        )
    )
    for positions in bins.groupby(list(bins.columns)).indices.values():
        rows = t[positions]
        contexts[1][rows] = y[rng.permutation(rows)]
    old = np.tile(reference, (2, 1))
    new = old.copy()
    conditional_loss = np.zeros(2)
    complete_bookings = 0
    active = np.zeros(len(ids), bool)
    for arm, ctx in enumerate(contexts):
        model = train_model(x, paid, train, y, ctx)
        for n, m in query.items():
            lj, states = joint(model, x, m, paid)
            before, after = cavity(lj, states, evidence[m])
            if arm == 0:
                independent = np.log(before) @ states.T + np.log1p(-before) @ (1 - states).T
                a, b = cavity(independent, states, evidence[m])
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
            old[arm, m], new[arm, m] = before, after
            scored = np.isin(m, q)
            active[m] |= scored & ((scored.sum(1)[:, None] - scored) > 0)
            # Only evaluation reads realized outcomes, after producing marginals.
            if tag != "full":
                mask = scored.all(1)
                observed = y[m[mask]].astype(int) @ (1 << np.arange(n))
                conditional_loss[arm] -= lj[mask][np.arange(mask.sum()), observed].sum()
                if arm == 0:
                    complete_bookings += int(mask.sum())
    np.testing.assert_allclose(old[:, q[~active[q]]], new[:, q[~active[q]]], atol=1e-10)
    old, new = old[:, q], new[:, q]
    assert np.isfinite(old).all() and np.isfinite(new).all()
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        q=q,
        ids=ids[q],
        train=ids[t],
        labels=y[t],
        reference=reference[q],
        old=old,
        new=new,
        joint_loss=conditional_loss,
        complete_bookings=complete_bookings,
        active=active[q],
    )
    tmp.replace(path)
    return old, new, conditional_loss, complete_bookings, active[q]


def main():
    OUT.mkdir(exist_ok=True)
    ids, y, best, known, later = load_booking_conformity()
    x, group, size, *_ = data(ids)
    paid = (x[FEES].to_numpy() > 0).any(1)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    scores = np.full((2, len(y)), np.nan)
    active = np.zeros(len(y), bool)
    loss = np.zeros(2)
    counted = 0
    folds = {}
    for k in (4, 0, 1, 2, 3):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        old, new, joint_loss, bookings, active[q] = forecast(
            f"fold{k}", x, group, size, paid, ids, y, best, t, q
        )
        scores[:, q] = replay(best[q], old, new, 0.25, 1e-7)
        loss += joint_loss
        counted += bookings
        folds[str(k)] = comparison(y[q], best[q], scores[0, q])
        print(k, folds[str(k)]["net"], bookings, flush=True)
    np.testing.assert_array_equal(np.isfinite(scores), np.tile(known, (2, 1)))

    def measures(mask):
        return {
            label: comparison(y[mask], best[: len(y)][mask], s[mask])
            for label, s in zip(("observed", "permuted"), scores)
        }

    all_stats = measures(known)
    net = all_stats["observed"]["net"]
    report = dict(
        reference=59376537,
        protocol=sha256(REPORT / "protocol.json"),
        folds=folds,
        all=all_stats,
        later=measures(later),
        scored_peer_available=measures(active),
        complete_multi_bookings=counted,
        mean_joint_log_loss=dict(zip(("observed", "permuted"), loss / counted)),
        full_fit=net > 0 and net >= all_stats["permuted"]["net"] and folds["4"]["net"] >= 0,
    )
    if report["full_fit"]:
        t, q = np.arange(len(y)), np.arange(len(y), len(ids))
        old, new, *_ = forecast("full", x, group, size, paid, ids, y, best, t, q)
        p = replay(best[q], old[0], new[0], 0.25, 1e-7)
        report["test_changes"] = int(((p >= 0.5) != (best[q] >= 0.5)).sum())
        freeze(
            ids[q],
            best[q],
            old[0],
            new[0],
            p,
            report,
            version="rank_first_booking_chain_evidence",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        {k: v["net"] for k, v in all_stats.items()},
        report["mean_joint_log_loss"],
        report["full_fit"],
        flush=True,
    )


if __name__ == "__main__":
    main()
