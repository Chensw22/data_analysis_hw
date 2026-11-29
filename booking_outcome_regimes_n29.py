"""Predict all-stay, mixed and all-transported bookings before allocating individual outcomes."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count, data, tree
from paired_view_interactions_n28 import matrices


def predict(x, grouped, mapping, sizes, state, y, train, query):
    train_orders = np.unique(mapping[train])
    query_orders = np.unique(mapping[query])
    assert not np.intersect1d(train_orders, query_orders).size
    group_model = tree().fit(grouped[train_orders], state[train_orders])
    group_prob = np.zeros((len(sizes), 3))
    group_prob[query_orders] = group_model.predict_proba(grouped[query_orders])
    stable = tree().fit(x[train], y[train]).predict_proba(x[query])[:, 1]
    mixed_train = train[state[mapping[train]] == 1]
    mixed = tree().fit(x[mixed_train], y[mixed_train]).predict_proba(x[query])[:, 1]

    # In a mixed two-person booking exactly one is transported. Reconcile the
    # two conditional estimates without using the actual booking outcome.
    double = sizes[mapping[query]] == 2
    pair = mapping[query[double]]
    assert np.all(np.unique(pair, return_counts=True)[1] == 2)
    raw = logit(mixed[double].clip(.003, .997))
    mixed[double] = expit(raw - np.bincount(pair, weights=raw, minlength=len(sizes))[pair] / 2)
    _, p_mixed, p_all = group_prob[mapping[query]].T
    return np.column_stack([stable, p_all + p_mixed * stable, p_all + p_mixed * mixed])


def run():
    frame, y, groups, ids, folds, confidence, base, masks, solo = data()
    n = len(y)
    _, index, sizes = np.unique(frame.PassengerId.str[:4], return_inverse=True, return_counts=True)
    seen = np.bincount(index[:n], minlength=len(sizes))
    assert ((seen == 0) | (seen == sizes)).all()
    positives = np.bincount(index[:n], weights=y, minlength=len(sizes))
    state = np.where(positives == 0, 0, np.where(positives == sizes, 2, 1))
    parts = matrices(frame)
    raw = np.column_stack(parts[:3])
    pool = pd.DataFrame(raw).groupby(index, sort=True)
    mean = pool.mean().to_numpy()
    spread = (pool.max() - pool.min()).to_numpy()
    grouped = np.c_[sizes, mean, spread]
    x = np.c_[raw, parts[3], mean[index], raw - mean[index]]
    result, cache = {}, {}
    for mode, fold in folds.items():
        probabilities = np.full((len(frame), 3), .5)
        for k in range(9):
            train = np.flatnonzero((fold != k) & ~solo[:n])
            query = np.flatnonzero((fold == k) & ~solo[:n]) if k < 8 else n + np.flatnonzero(~solo[n:])
            if k == 8 and mode == 'ordered':
                probabilities[query] = cache['random'][query]
            else:
                probabilities[query] = predict(x, grouped, index, sizes, state, y, train, query)
        assert np.isfinite(probabilities).all()
        cache[mode] = probabilities
        direct, group_only, joint = logit(probabilities.clip(.003, .997)).T
        parent = base[mode]
        signed = np.where(parent, 1., -1.) * confidence
        proposed = ~solo & ((joint >= 0) != parent)
        rules = dict(joint=proposed, incremental=proposed & ((signed + joint - direct >= 0) != parent),
                     mixed_member_effect=proposed & ((signed + joint - group_only >= 0) != parent))
        scores = {}
        for name, flip in rules.items():
            wrong = parent[:n] != y
            scores[name] = {key: count(flip[:n], pop, wrong) for key, pop in masks[mode].items()}
            scores[name]['test'] = int(flip[n:].sum())
            scores[name]['accuracy'] = float(np.mean((parent[:n] ^ flip[:n])[masks[mode]['all']] == y[masks[mode]['all']]))
        result[mode] = scores
        print(mode, scores['incremental'], flush=True)
    out = ART / 'nov29_booking_outcome_regimes'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / 'aligned.npz', ids=ids, y=y, **cache)
    (ROOT / 'reports/nov23_matched_learning_curve/booking_outcome_regimes.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(2):
        run()
