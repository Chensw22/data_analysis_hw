"""Learn distinct passenger profiles within each outcome, each with its own dependency tree."""
import json
from itertools import combinations

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count, data
from manifest_tree_mixture_n27 import discretize


def component(x, t, q, weights, sizes, use_tree):
    n = weights.sum()
    mass = 16.
    marg = [(np.bincount(x[t, i], weights, minlength=size) + mass/size) / (n + mass)
            for i, size in enumerate(sizes)]
    ll = sum(np.log(m[x[q, i]]) for i, m in enumerate(marg))
    if not use_tree:
        return ll
    mi = np.zeros((len(sizes), len(sizes)))
    ratios = {}
    for i, j in combinations(range(len(sizes)), 2):
        size = sizes[i] * sizes[j]
        bins = x[t, i] * sizes[j] + x[t, j]
        joint = (np.bincount(bins, weights, minlength=size).reshape(sizes[i], sizes[j]) + mass/size) / (n + mass)
        log_ratio = np.log(joint / np.outer(marg[i], marg[j]))
        ratios[i, j] = log_ratio
        mi[i, j] = mi[j, i] = np.sum(joint * log_ratio)
    edges = minimum_spanning_tree(1 + mi.max() - mi).tocoo()
    assert len(edges.row) == len(sizes)-1
    for a, b in zip(edges.row, edges.col):
        i, j = sorted((a, b))
        ll += ratios[i, j][x[q, i], x[q, j]]
    return ll


def fit(x, onehot, sizes, y, train, query):
    classes = []
    for outcome in [False, True]:
        t = train[y[train] == outcome]
        q = np.r_[t, query]
        labels = KMeans(n_clusters=3, n_init=3, random_state=29131).fit_predict(onehot[t])
        initial = .1/3 + .9 * np.eye(3)[labels]
        single = component(x, t, query, np.ones(len(t)), sizes, True)
        output = [single]
        for use_tree in [False, True]:
            memberships = initial.copy()
            for _ in range(10):
                weight = (memberships.sum(axis=0) + 2)/(len(t) + 6)
                ll = np.column_stack([np.log(weight[k]) + component(x, t, q, memberships[:, k], sizes, use_tree)
                                      for k in range(3)])
                memberships = np.exp(ll[:len(t)] - logsumexp(ll[:len(t)], axis=1, keepdims=True))
            output.append(logsumexp(ll[len(t):], axis=1))
        classes.append(np.column_stack(output) + np.log(len(t)/len(train)))
    return np.stack(classes, axis=1)


def run():
    frame, y, groups, ids, folds, conf, base, masks, _ = data()
    x = discretize(frame)
    sizes = x.max(axis=0) + 1
    onehot = np.column_stack([np.eye(size)[x[:, j]] for j, size in enumerate(sizes)])
    n = len(y)
    report, cache = {}, {}
    for tag, fold in folds.items():
        ll = np.empty((len(ids), 2, 3))
        for k in range(9):
            t = np.flatnonzero(fold != k)
            q = np.flatnonzero(fold == k) if k < 8 else np.arange(n, len(ids))
            assert not np.isin(groups[t], frame.PassengerId.iloc[q].str[:4]).any()
            if k == 8 and tag == 'ordered':
                ll[q] = cache['random'][q]
            else:
                ll[q] = fit(x, onehot, sizes, y, t, q)
        assert np.isfinite(ll).all()
        raw = ll[:, 1] - ll[:, 0]
        single, independent, mixed = raw.T
        b = base[tag]
        wrong = b[:n] != y
        margin = np.where(b, 1., -1.) * conf
        dissent = (mixed >= 0) != b
        profile = dissent & ((margin + mixed - single >= 0) != b)
        joint = profile & ((margin + mixed - independent >= 0) != b)
        result = {'held_log_joint_density': ll[np.arange(n), y.astype(int)].mean(0).tolist(),
                  'individual_accuracy': ((raw[:n] >= 0) == y[:, None]).mean(0).tolist()}
        for name, action in [('direct', dissent), ('latent_profile', profile), ('both_increments', joint)]:
            result[name] = {s: count(action[:n], m, wrong) for s, m in masks[tag].items()}
            result[name]['test'] = int(action[n:].sum())
        cache[tag] = ll
        report[tag] = result
        print(tag, result['individual_accuracy'], result['both_increments'], flush=True)
    out = ART / 'nov29_latent_travel_profile_trees'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / 'aligned.npz', ids=ids, y=y, **cache)
    (ROOT / 'reports/nov23_matched_learning_curve/latent_travel_profile_trees.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(2):
        run()
