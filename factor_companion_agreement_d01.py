"""Predict whether two companions share an outcome, then who travels in each case."""
import json
from itertools import combinations

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from six_scored_releases_d01 import load

OUT = ART / 'dec01_factor_companion_agreement'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/factor_companion_agreement_d01.json'


def probability(x, y, weight, t, q):
    return boost().fit(x[t], y[t], sample_weight=weight[t]).predict_proba(x[q])[:, 1]


def train(edges, x, size, y, fold):
    n = len(y)
    a, b = edges.T
    np.testing.assert_array_equal(fold[a], fold[b])
    # Split files contain complete orders; labels for test pairs are never available.
    np.testing.assert_array_equal(a < n, b < n)
    labeled = a < n
    truth = np.zeros(len(size), bool)
    truth[:n] = y
    same = truth[a] == truth[b]
    weight = 1. / (size[a] - 1)
    mean = (x[a] + x[b]) / 2
    diff = x[a] - x[b]
    symmetric = np.column_stack([mean, abs(diff), size[a]])
    # For different outcomes the probability for the reversed pair must complement
    # the first. For equal outcomes the common probability is invariant to order.
    oriented = np.r_[a, b]
    ordered = np.vstack([np.column_stack([mean, diff]), np.column_stack([mean, -diff])])
    pool = np.zeros((len(size), 4))
    for k in np.unique(fold):
        t = np.flatnonzero(labeled & (fold[a] != k))
        q = np.flatnonzero(fold[a] == k)
        agree = probability(symmetric, same, weight, t, q)
        both = probability(symmetric, truth[a], weight, t[same[t]], q)
        different = t[~same[t]]
        stacked = np.r_[q, q + len(a)]
        orient = probability(ordered, truth[oriented], np.tile(weight, 2),
                             np.r_[different, different + len(a)], stacked)
        first, reverse = np.split(orient, 2)
        left_only = (first + 1 - reverse) / 2
        direct = probability(ordered, truth[oriented], np.tile(weight, 2), np.r_[t, t+len(a)], stacked)
        # The last column is an oracle diagnostic using the actual peer label and
        # is written only for labeled rows, never as a prediction for test data.
        p11 = agree * both
        p00 = agree * (1 - both)
        p10 = (1 - agree) * left_only
        p01 = (1 - agree) * (1 - left_only)
        for focal, peer, only, opposite, ordinary in (
                (a[q], b[q], p10, p01, direct[:len(q)]),
                (b[q], a[q], p01, p10, direct[len(q):])):
            marginal = p11 + only
            revealed = np.where(truth[peer], p11 / (p11 + opposite), only / (only + p00))
            values = np.column_stack([ordinary, marginal, agree, np.where(peer<n, revealed, 0)])
            np.add.at(pool, focal, values * weight[q, None])
    pool[size == 1] = np.nan
    pool[n:, 3] = np.nan
    return pool


def run():
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f) for f in ('train.csv', 'test.csv')], ignore_index=True)
    group = frame.PassengerId.str[:4]
    size = group.map(group.value_counts()).to_numpy()
    edges = np.asarray([pair for members in frame.groupby(group).indices.values()
                        for pair in combinations(members, 2)])
    x = np.column_stack(matrices(frame)[:3])
    ids, y, parent, known, later, six, _ = load()
    np.testing.assert_array_equal(ids, frame.PassengerId)
    with np.load(ART / 'dec01_inventory_support_model_disagreements/aligned.npz') as data:
        np.testing.assert_array_equal(ids, data['ids'])
        quiet = six & ~data['votes'].any(1)
    n = len(y)
    multi = size > 1
    wrong = y != parent[:n]
    def evaluate(change):
        return {k: count(change[:n], known & scope, wrong) for k, scope in {
            'all': multi[:n], 'shared': six[:n], 'unreached': quiet[:n], 'late': later}.items()} | {
            'test': int(change[n:].sum())}
    partitions = {tag: allocation(group, tag, 4) for tag in ('peer-51083','peer-74093')}
    partitions['contiguous'] = np.minimum(3, group.astype(int).to_numpy()*4//(group.astype(int).max()+1))
    flags = []
    results = {}
    OUT.mkdir(exist_ok=True)
    for tag, fold in partitions.items():
        scores = train(edges, x, size, y, fold)
        np.testing.assert_array_equal(np.isfinite(scores[:, :3]).all(1), multi)
        plain, marginal, _, revealed = scores.T
        choice = marginal >= .5
        edit = multi & (choice != parent)
        novel = edit & (choice != (plain >= .5))
        oracle = multi[:n] & ((revealed[:n] >= .5) != parent[:n])
        oracle_stats = count(oracle, known & six[:n], wrong)
        results[tag] = dict(direct=evaluate(edit), factor_only=evaluate(novel),
            known_peer_oracle_shared=oracle_stats, factor_vs_plain=count(multi[:n] & (choice[:n] != (plain[:n]>=.5)),
                known, (plain[:n]>=.5)!=y))
        flags.append(novel)
        np.savez_compressed(OUT/f'{tag}.npz', ids=ids, y=y, scores=scores[:,:3], novel=novel)
    results['two_of_three_factor_only'] = evaluate(np.stack(flags).sum(0)>=2)
    results['cohort'] = {k: dict(errors=int(np.sum(known & s & wrong)),correct=int(np.sum(known & s & ~wrong)))
                         for k,s in dict(shared_multi=six[:n]&multi[:n], unreached_multi=quiet[:n]&multi[:n]).items()}
    REPORT.write_text(json.dumps(dict(results=results, reference=59194640, method=
        'Average the two mutually exclusive paths to transport: both companions transported, or only the focal '
        'passenger transported. Train same-outcome, both-within-same, orientation-within-different, and matched '
        'direct classifiers leaving out whole bookings. The oracle additionally reveals each true peer outcome '
        'only to diagnose potential information on labeled rows.'), indent=2)+'\n')
    print(json.dumps(results))


if __name__ == '__main__':
    run()
