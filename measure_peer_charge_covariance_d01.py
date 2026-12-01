"""Test expense coupling between services among a passenger's other booking members."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec01_measure_peer_charge_covariance'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/measure_peer_charge_covariance_d01.json'
TAGS = ('peer-covariance-64489', 'peer-covariance-91673', 'contiguous')
ARMS = ('raw', 'peer_marginals', 'real_coupling', 'shuffled_coupling', 'positive_coupling_only')
FIRST, SECOND = np.triu_indices(len(FEES), 1)


def coupling(charges):
    actual = np.nan_to_num(charges)
    paired = np.isfinite(charges[:, FIRST]) & np.isfinite(charges[:, SECOND])
    amount = np.log1p(actual) / 5
    active = (actual > 0).astype(float)
    signals = []
    for values in (amount, active):
        left, right = values[:, FIRST], values[:, SECOND]
        n = np.maximum(paired.sum(0), 1)
        first = (left * paired).sum(0) / n
        second = (right * paired).sum(0) / n
        together = (left * right * paired).sum(0) / n
        signals.append(np.where(n >= 2, together - first * second, 0.))
    return np.concatenate(signals)


def peer_features(frame):
    amounts = frame[FEES].to_numpy()
    groups = frame.PassengerId.str[:4].to_numpy()
    seed = np.random.default_rng(47653)
    marginal = np.zeros((len(frame), len(FEES) * 4))
    actual = np.zeros((len(frame), len(FIRST)*2))
    placebo = np.zeros_like(actual)
    eligible = np.zeros(len(frame), bool)
    data = pd.Series(np.arange(len(frame))).groupby(groups, sort=False)
    for _, members in data:
        rows = members.to_numpy()
        if len(rows) < 3:
            continue
        for focal in rows:
            other = rows[rows != focal]
            fees = amounts[other]
            paid = (fees > 0)
            available = np.isfinite(fees)
            n = available.sum(0)
            values = np.log1p(np.nan_to_num(fees)) / 5
            mean = values.sum(0) / np.maximum(n, 1)
            variance = (values**2).sum(0) / np.maximum(n, 1) - mean**2
            marginal[focal] = np.r_[n / len(other), paid.mean(0), mean, variance]
            actual[focal] = coupling(fees)
            # Shuffle finite amounts by service among companions. All marginal
            # values and every exact observation/missing indicator stay fixed.
            moved = fees.copy()
            for j in range(len(FEES)):
                available_rows = available[:, j]
                moved[available_rows, j] = seed.permutation(fees[available_rows, j])
            np.testing.assert_array_equal(np.isnan(fees), np.isnan(moved))
            np.testing.assert_array_equal(np.sort(fees, axis=0), np.sort(moved, axis=0))
            placebo[focal] = coupling(moved)
            eligible[focal] = True
    return groups, eligible, marginal, actual, placebo


def run():
    ids, y, parent, known, late, same, quiet, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv', 'test.csv')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    groups, eligible, marginal, real, placebo = peer_features(frame)
    own = np.column_stack(matrices(frame))
    data = [own, np.c_[own, marginal], np.c_[own, marginal, real],
            np.c_[own,marginal,placebo], np.c_[own,marginal,real[:,len(FIRST):]]]
    wrong = y != parent[:n]
    paid = frame[FEES].gt(0).to_numpy()
    mixed = paid[:, [1,2]].any(1) & paid[:, [0,3,4]].any(1)
    regions = dict(all=known, common=known&same[:n], persistent=known&quiet[:n], late=late,
                   mixed=known&mixed[:n], mixed_negative=known&mixed[:n]&~parent[:n])
    def score(mask):
        return {key:count(mask[:n], scope, wrong) for key,scope in regions.items()} | {'test':int(mask[n:].sum())}
    learning = ~np.isin(groups[:n], np.unique(groups[:n][late]))
    OUT.mkdir(exist_ok=True)
    numeric = groups.astype(int)
    details = {}
    proposals = []
    for tag in TAGS:
        fold = numeric*4//(numeric.max()+1) if tag == 'contiguous' else allocation(groups,tag,4)
        logits = np.full((len(ids),len(ARMS)), np.nan)
        for k in range(4):
            train = np.flatnonzero(learning & (fold[:n] != k))
            query = np.flatnonzero(fold == k)
            assert not np.isin(groups[train], groups[query]).any()
            for j, design in enumerate(data):
                logits[query,j] = boost().fit(design[train],y[train]).predict(design[query], raw_score=True)
        assert np.isfinite(logits).all()
        v = logits >= 0
        raw, marginal_only, coupled, shuffled, binary = (v != parent[:,None]).T
        decisions = dict(coupled=eligible&coupled, from_marginals=eligible&coupled&~marginal_only,
                         only_real=eligible&coupled&~marginal_only&~raw&~shuffled,
                         supported_by_positive=eligible&coupled&binary&~marginal_only&~raw&~shuffled)
        proposals.append(decisions)
        details[tag] = dict(all_correct=np.sum((v[:n]==y[:,None])&known[:,None],axis=0).tolist(),
                            eligible_correct=np.sum((v[:n]==y[:,None])&(known&eligible[:n])[:,None],axis=0).tolist(),
                            mixed_eligible_correct=np.sum((v[:n]==y[:,None])&(known&eligible[:n]&mixed[:n])[:,None],axis=0).tolist(),
                            actions={key:score(flag) for key,flag in decisions.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,parent=parent,fold=fold,logits=logits,**decisions)
    repeat = {key:np.stack([p[key] for p in proposals]).sum(0)>=2 for key in proposals[0]}
    details['repeated'] = {key:score(v) for key,v in repeat.items()}
    np.savez_compressed(OUT/'actions.npz',ids=ids,y=y,parent=parent,**repeat)
    result = dict(reference=59199611,arms=ARMS,eligible=score(eligible),splits=details,method=
        'Every feature uses only observable fields. Separately remove each focal passenger from their '
        'booking and compute covariance between log amounts and co-occurrence of positive charges among '
        'the remaining passengers. Compare per-service marginal features, permuting finite amounts among '
        'companions independently for each field without changing amount lists or missingness, and replacing '
        'amount covariance with binary co-occurrence only. Booking size must be at least three for a change. '
        'Fit the same classifier in all variants. Whole held-out bookings, including every reserved later booking, '
        'provide no outcome labels to any model. Repeated means at least two of three grouped partitions.')
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    for tag in TAGS:print(tag,details[tag]['eligible_correct'],details[tag]['mixed_eligible_correct'])
    print(details['repeated'])


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
