"""Check whether errors recur across bookings after matching the incumbent decision and confidence."""
import json

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count, data
from paired_view_interactions_n28 import matrices
from tilted_learning_paths_n29 import split_test


def neighbor_rates(distances, ref, groups, errors):
    # One vote per reference booking. Remove the entire query booking upstream.
    indices = np.argsort(distances, axis=1, kind='stable')
    rates = []
    for ranks, order in zip(indices, distances):
        valid = ranks[np.isfinite(order[ranks])]
        _, first = np.unique(groups[ref[valid]], return_index=True)
        selected = ref[valid[np.sort(first)[:32]]]
        assert len(selected) == 32
        rates.append([errors[selected[:8]].mean(), errors[selected].mean()])
    return np.array(rates)


def measure(r, scope, wrong, groups, parent):
    rows = np.flatnonzero(scope)
    top = rows[np.argsort(-r[rows], kind='stable')[:int(np.ceil(.1 * len(rows)))]]
    high = (r > .5) & scope
    return dict(passengers=len(rows), errors=int(wrong[rows].sum()), auc=float(roc_auc_score(wrong[rows], r[rows])),
                top_decile_size=len(top), top_decile_errors=int(wrong[top].sum()),
                predicted_over_half=count(high, scope, wrong), distinct_flipped_orders=int(np.unique(groups[high]).size))


def run():
    frame, y, g, ids, folds, conf, base, masks, _ = data()
    n = len(y)
    groups = frame.PassengerId.str[:4].to_numpy()
    views = matrices(frame)
    x = np.column_stack(views)
    report, saved = {}, {}
    for tag, fold in folds.items():
        parent = base[tag]
        wrong = parent[:n] != y
        test_fold = split_test(groups[n:], tag, g, fold)
        scores = np.empty((len(ids), 3, 2))
        for k in range(8):
            t = np.flatnonzero(fold != k)
            h = np.flatnonzero(fold == k)
            query = np.r_[h, n + np.flatnonzero(test_fold == k)]
            assert not np.isin(groups[query], groups[t]).any()
            forest = ExtraTreesClassifier(n_estimators=96, min_samples_leaf=18, max_features=.65,
                                          n_jobs=2, random_state=29933).fit(x[t], y[t])
            leaves = forest.apply(x)
            scaled = np.column_stack([v / v[t].std(axis=0).clip(.35) / np.sqrt(v.shape[1]) for v in views])
            for decision in [False, True]:
                ref = h[masks[tag]['all'][h] & (parent[h] == decision)]
                q = query[parent[query] == decision]
                delta = abs(conf[q, None] - conf[ref])
                profile = cdist(scaled[q], scaled[ref], 'euclidean')
                leaf = cdist(leaves[q], leaves[ref], 'hamming')
                # Put distances on comparable scales using reference rows only.
                for j, d in enumerate([delta, profile, leaf]):
                    med = np.median(d[q < n])
                    if j == 0:
                        mixed = delta.copy()
                    else:
                        mixed = d / max(med, .01) + delta / max(np.median(delta[q < n]), .01)
                    mixed[groups[q, None] == groups[ref]] = np.inf
                    scores[q, j] = neighbor_rates(mixed, ref, groups, wrong)
        assert np.isfinite(scores).all()
        risk = scores.mean(axis=2)
        summary = {}
        for j, name in enumerate(['confidence', 'raw_profile', 'forest_profile']):
            summary[name] = {s: measure(risk[:n, j], mask, wrong, g, parent[:n]) for s, mask in masks[tag].items()}
        flip = (risk[:, 0] <= .5) & (risk[:, 1] > .5) & (risk[:, 2] > .5)
        summary['both_profiles_above_half'] = {s: count(flip[:n], mask, wrong) for s, mask in masks[tag].items()}
        summary['both_profiles_test'] = int(flip[n:].sum())
        report[tag] = summary
        saved[tag] = scores
        print(tag, summary['forest_profile']['hard'], summary['both_profiles_above_half']['all'], flush=True)
    dest = ART / 'nov29_matched_error_neighborhoods'
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest / 'aligned.npz', ids=ids, y=y, **saved)
    (ROOT / 'reports/nov23_matched_learning_curve/matched_error_neighborhoods.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(2):
        run()
